"""Economic review of rule-built blends (owner 2026-12-01): two signals with in-sample Sharpe
are not blended without an economic reason.

Which blends: the repair children built by rule or by the repair model's partner alone,
``levers`` (breadth_blend, recipe_blend, blend_other_dataset). The Blend Planner's blends
already carry a planned mechanism and its own review (blend_planner.py).

Method, once per repair wave that holds such blends:
1. One model call (``prompts.blend_check_system``): for each blend the reviewer sees the
   alpha's hypothesis and expression and the partner (expression, dataset, its fields'
   BRAIN descriptions, weight). It keeps a blend only when the alpha and the partner each
   have their own economic reason, the partner is a different idea, and the two are
   complementary for a stated reason; for a kept blend it writes the mechanism (at least
   ``min_mechanism_chars``), which becomes the blend's hypothesis text (the rule tag at the
   front is kept: lineage code reads it).
2. Blends not kept, not reviewed, or with a short mechanism are dropped; when no reviewer is
   available every such blend is dropped (never simulated unreviewed).

Reviewer: ``models`` in order (helper models only, never ``models.generation_only``), minus
the ``exclude_top_generators`` strongest generator models (compare.generator_strength: share
of fresh alphas reaching best |Sharpe| >= ``strong_sharpe``, at least ``min_alphas`` fresh
alphas), recomputed from memory at each run start: the strongest generators' free calls go
to writing alphas.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Mapping

from .config import ConfigError
from .fastexpr import FastExprError, analyze
from .generator import GenerationError, ask_json
from .legs import blend_partner
from .llm import ModelDown

_TAGS = re.compile(r"^(\s*\[[^\]]*\]\s*)+")


@dataclass(frozen=True)
class BlendCheckConfig:
    enabled: bool = False
    levers: tuple[str, ...] = ("breadth_blend", "recipe_blend", "blend_other_dataset")
    models: tuple[str, ...] = ()          # reviewer preference order; () = the critic list
    exclude_top_generators: int = 2
    strong_sharpe: float = 1.25
    min_alphas: int = 20
    min_mechanism_chars: int = 40
    max_fields_per_partner: int = 6

    @classmethod
    def from_dict(cls, raw) -> "BlendCheckConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ConfigError("agents config: blend_check must be a mapping")
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"agents config: blend_check: unknown keys {sorted(unknown)}")
        kw: dict = {}
        if "enabled" in raw:
            if not isinstance(raw["enabled"], bool):
                raise ConfigError("agents config: blend_check.enabled must be true or false")
            kw["enabled"] = raw["enabled"]
        for k in ("levers", "models"):
            if k in raw:
                v = raw[k] or []
                if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                    raise ConfigError(f"agents config: blend_check.{k} must be a list of names")
                kw[k] = tuple(v)
        for k in ("exclude_top_generators", "min_alphas", "min_mechanism_chars",
                  "max_fields_per_partner"):
            if k in raw:
                v = raw[k]
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ConfigError(f"agents config: blend_check.{k} must be an integer >= 0")
                kw[k] = v
        if "strong_sharpe" in raw:
            v = raw["strong_sharpe"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ConfigError("agents config: blend_check.strong_sharpe must be > 0")
            kw["strong_sharpe"] = float(v)
        return cls(**kw)


def reviewer_models(cfg: BlendCheckConfig, candidates: list[str], generators: list[str],
                    ranking: list[tuple[str, float, int]]) -> tuple[list[str], list[str]]:
    """(reviewer models in order, excluded top generators). ``candidates``: helper models in
    preference order; ``ranking``: compare.generator_strength."""
    top = [m for m, _, _ in ranking if m in generators][:cfg.exclude_top_generators]
    return [m for m in candidates if m not in top], top


@dataclass
class CheckResult:
    kept: list = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    llm_calls: int = 0


def _field_lines(partner: str, meta: Mapping[str, dict], spec, limit: int) -> list[str]:
    try:
        used = analyze(partner, spec).fields_used
    except FastExprError:
        return []
    out = []
    for f in used:
        if f in spec.base_fields or f in spec.groups:
            continue
        m = meta.get(f) or {}
        desc = " ".join((m.get("description") or "").split())[:140]
        out.append(f"{f} ({m.get('dataset') or '?'}): {desc}")
        if len(out) >= limit:
            break
    return out


def blend_rows(children: list, meta: Mapping[str, dict], spec, cfg: BlendCheckConfig) -> list[dict]:
    """The prompt's view of each blend child: partner, weight, dataset, field descriptions."""
    rows = []
    for c in children:
        got = blend_partner(c.expression, spec)
        partner, weight = got if got else (None, None)
        rows.append({"lever": c.lever, "partner": partner, "weight": weight,
                     "fields": _field_lines(partner, meta, spec, cfg.max_fields_per_partner)
                     if partner else []})
    return rows


def with_mechanism(hypothesis: str | None, base_hypothesis: str | None, mechanism: str,
                   model: str) -> str:
    """The blend's hypothesis: its rule tags (read by lineage code), the alpha's own
    hypothesis, then the reviewed mechanism."""
    m = _TAGS.match(hypothesis or "")
    tags = m.group(0).strip() + " " if m else ""
    base = _TAGS.sub("", base_hypothesis or "").strip()
    return (f"{tags}{base} Blend mechanism (reviewed by {model}): {mechanism}").strip()


def review(llm, base, children: list, meta: Mapping[str, dict], spec, cfg: BlendCheckConfig,
           *, context: str, max_output: int) -> CheckResult:
    """Keep the blend children the reviewer finds economically coherent (module doc)."""
    from .prompts import blend_check_system, blend_check_user
    out = CheckResult()
    if not children:
        return out
    if llm is None:
        out.notes.append(f"blend check: no reviewer model; {len(children)} blend(s) dropped "
                         f"(never simulated unreviewed)")
        return out
    rows = blend_rows(children, meta, spec, cfg)
    try:
        reply, calls = ask_json(llm, blend_check_system(context, cfg.min_mechanism_chars),
                                blend_check_user(base, rows), max_output=max_output)
        out.llm_calls += calls
    except (GenerationError, ModelDown) as exc:
        out.notes.append(f"blend check unavailable ({str(exc)[:120]}); {len(children)} "
                         f"blend(s) dropped")
        return out
    items = reply.get("reviews") if isinstance(reply, dict) else reply
    verdict = {}
    for r in items if isinstance(items, list) else []:
        if isinstance(r, dict) and isinstance(r.get("index"), int):
            verdict[r["index"]] = r
    model = getattr(llm, "model", "reviewer")
    for i, c in enumerate(children):
        r = verdict.get(i) or {}
        mech = " ".join(str(r.get("mechanism") or "").split())
        why = " ".join(str(r.get("reason") or "").split())[:160]
        if r.get("keep") is not True:
            out.notes.append(f"blend check: {c.lever} dropped: {why or 'not kept'}")
            continue
        if len(mech) < cfg.min_mechanism_chars:
            out.notes.append(f"blend check: {c.lever} dropped: mechanism missing or shorter "
                             f"than {cfg.min_mechanism_chars} characters")
            continue
        out.kept.append(dataclasses.replace(
            c, hypothesis=with_mechanism(c.hypothesis, base.hypothesis, mech, model)))
        out.notes.append(f"blend check: {c.lever} kept: {mech[:100]}")
    return out

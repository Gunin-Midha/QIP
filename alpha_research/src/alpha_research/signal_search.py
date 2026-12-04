"""Signal search: BRAIN simulations that cost no model call (owner 2026-12-01).

Why: across 549 fresh alphas in memory, every one of our 19 accepts traces back to a root
that already had Sharpe >= ~1.25 (raw or risk-neutralized) and was then blended or
neutralized; 40 of the 76 strong roots never got a repair at all (rejected on recent
Sharpe, fitness or Sharpe). A run uses ~60 of BRAIN's 5,000 daily simulations while the
free model calls run out. Three parts, none of which asks a model:

1. Field scan (``field_scan``). At a run's start, for each of its markets, simulate
   ``per_region`` fields alone in a fixed simple form (``forms``, e.g.
   ``rank(ts_backfill(f, 63))``) under the market's group neutralization. Chosen fields:
   signal role (not id/time/category), not crowded or heavily used, coverage >=
   ``min_coverage`` when known, never in one of our alphas in that market and never scanned
   there, datasets with >= ``min_dataset_alphas`` BRAIN alphas first (thin datasets gave
   mean |Sharpe| 0.35), at most ``per_dataset`` per dataset per run, datasets in turn so the
   scan spreads. Results are memory like any alpha (lever ``field_scan``): they reach the
   Generator as "tested alone" lines and as blend partners (strategy.signal_evidence), the
   Arm Designer and the Director's evidence floor, and a strong one gets a root wave (3).
   This adds evidence; it never limits the fields the Generator sees.

2. Neutralization grid (``root_waves.grid_*``). A root (fresh, critic revision or scan)
   with some signal (best usable Sharpe >= ``grid_share`` x the market's bar) that got no
   repair wave is simulated under BRAIN's factor neutralizations (``grid_levers``). From
   memory (142 mechanical repair children): STATISTICAL lifted Sharpe >= 1.5x in 24% of
   tries, SLOW 21%, SLOW_AND_FAST 18%; windows, decay, rank, smoothing, truncation and
   backfill never did (0%), so they are not in the grid.

3. Strong-root wave (``root_waves.strong_*``). A root whose usable raw Sharpe is >=
   ``strong_share`` x bar and that got no repair wave gets the proven recipe: analyst net
   revision breadth blends (breadth.py) and an accepted blend's partner (recipe_blend),
   plus the grid's first neutralization when room is left. A negative root where flips
   mirror gets its flip alone first (the lineage continues from the flipped child).
   Memory: breadth blends of strong parents median +0.32 Sharpe (16 of 28 >= 1.58),
   recipe blends +0.85 (12 of 16).

Usable Sharpe: raw when positive, |raw| when negative and the market mirrors flips
(config.RepairPolicy.sign_mirrors), else nothing; risk-neutralized Sharpe counts for the
grid only (a factor neutralization is what realises it).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Collection, Mapping

from .config import ConfigError
from .evaluator import risk_neutralized_sharpe
from .fastexpr import FastExprError, analyze
from .generator import crowd_sets, dataset_facts, field_role

SCAN_LEVER = "field_scan"
SCAN_MODEL = "field_scan"           # CandidateRecord.model of scan alphas (not an arm model)
SCAN_PROMPT = "scan-v1"
GRID_LEVER_PREFIX = "grid"          # report tag only; children keep their own lever names
ROOT_LEVERS = (None, "", "critic_revision", SCAN_LEVER)
_TAG = re.compile(r"\[scan field=([A-Za-z0-9_.]+)\]")


@dataclass(frozen=True)
class ScanConfig:
    enabled: bool = False
    per_region: int = 12            # scan simulations per market per run
    per_dataset: int = 2            # at most this many fields of one dataset per run
    min_coverage: float = 0.3       # skip fields with known coverage below this
    min_dataset_alphas: int = 300   # datasets with fewer BRAIN alphas only after the others
    forms: tuple[str, ...] = ("rank(ts_backfill({f}, 63))",)
    vector_wrap: str = "vec_avg"    # VECTOR fields enter the form as vec_avg(f)
    show_min_sharpe: float = 0.5    # Generator: scanned fields at |Sharpe| >= this are listed
    show_max: int = 8               # ... at most this many
    # fields at least this many BRAIN alphas use come first (someone found them usable,
    # crowded ones are out anyway); fewer only after those run out. A dry run on the USA
    # catalog without it picked 1-alpha fields such as an LSTM node and a 20-F filing flag
    min_field_alphas: int = 5
    # descriptions that say the field is no signal (a flag, a calendar value, a raw price
    # level); case-insensitive regular expressions searched in BRAIN's description
    skip_descriptions: tuple[str, ...] = ()
    # field ids that say the same (searched case-insensitively in the id): run
    # rs20261201104715 scanned industry_classification_level2 (Sharpe -3.28: an industry
    # code ranked as a number), china_top1000_method2_grouping20 and
    # sector_dividend_currency_code_nogics, whose descriptions matched no pattern
    skip_names: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw) -> "ScanConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ConfigError("agents config: field_scan must be a mapping")
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"agents config: field_scan: unknown keys {sorted(unknown)}")
        kw: dict = {}
        if "enabled" in raw:
            if not isinstance(raw["enabled"], bool):
                raise ConfigError("agents config: field_scan.enabled must be true or false")
            kw["enabled"] = raw["enabled"]
        for k in ("per_region", "per_dataset", "min_dataset_alphas", "show_max",
                  "min_field_alphas"):
            if k in raw:
                v = raw[k]
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ConfigError(f"agents config: field_scan.{k} must be an integer >= 0")
                kw[k] = v
        for k in ("min_coverage", "show_min_sharpe"):
            if k in raw:
                v = raw[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                    raise ConfigError(f"agents config: field_scan.{k} must be a number >= 0")
                kw[k] = float(v)
        if "forms" in raw:
            forms = raw["forms"]
            if (not isinstance(forms, list) or not forms
                    or not all(isinstance(x, str) and "{f}" in x for x in forms)):
                raise ConfigError("agents config: field_scan.forms must be a list of "
                                  "expressions containing {f}")
            kw["forms"] = tuple(forms)
        for key in ("skip_descriptions", "skip_names"):
            if key not in raw:
                continue
            v = raw[key]
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                raise ConfigError(f"agents config: field_scan.{key} must be a list "
                                  "of regular expressions")
            for x in v:
                try:
                    re.compile(x)
                except re.error as exc:
                    raise ConfigError(f"agents config: field_scan.{key}: bad "
                                      f"pattern {x!r}: {exc}") from None
            kw[key] = tuple(v)
        if "vector_wrap" in raw:
            if not isinstance(raw["vector_wrap"], str) or not raw["vector_wrap"]:
                raise ConfigError("agents config: field_scan.vector_wrap must be an operator")
            kw["vector_wrap"] = raw["vector_wrap"]
        return cls(**kw)


@dataclass(frozen=True)
class RootWaveConfig:
    enabled: bool = False
    strong_share: float = 0.76      # x the market's Sharpe bar (1.2 at 1.58)
    strong_fixes: int = 3
    grid_share: float = 0.4         # x bar (0.63 at 1.58)
    grid_levers: tuple[str, ...] = ("neutralize_statistical", "neutralize_slow",
                                    "neutralize_slow_and_fast")
    grid_fixes: int = 2
    max_resume: int = 3             # roots in memory given a wave at a run's start

    @classmethod
    def from_dict(cls, raw) -> "RootWaveConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ConfigError("agents config: root_waves must be a mapping")
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"agents config: root_waves: unknown keys {sorted(unknown)}")
        kw: dict = {}
        if "enabled" in raw:
            if not isinstance(raw["enabled"], bool):
                raise ConfigError("agents config: root_waves.enabled must be true or false")
            kw["enabled"] = raw["enabled"]
        for k in ("strong_fixes", "grid_fixes", "max_resume"):
            if k in raw:
                v = raw[k]
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ConfigError(f"agents config: root_waves.{k} must be an integer >= 0")
                kw[k] = v
        for k in ("strong_share", "grid_share"):
            if k in raw:
                v = raw[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 3:
                    raise ConfigError(f"agents config: root_waves.{k} must be in (0, 3]")
                kw[k] = float(v)
        if "grid_levers" in raw:
            v = raw["grid_levers"]
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                raise ConfigError("agents config: root_waves.grid_levers must be a list of "
                                  "lever names")
            kw["grid_levers"] = tuple(v)
        return cls(**kw)


# ---------------------------------------------------------------------------- roots

def is_root(c) -> bool:
    """A fresh idea: a Generator alpha, its Critic revision, or a field scan."""
    return getattr(c, "lever", None) in ROOT_LEVERS


def usable_sharpe(result, mirrors: bool) -> float | None:
    """Raw Sharpe as an alpha could use it: positive as is, negative by its flip where flips
    mirror; None otherwise or when not measured."""
    s = getattr(result, "sharpe", None)
    if result is None or result.status != "complete" or not isinstance(s, (int, float)):
        return None
    if s >= 0:
        return float(s)
    return float(-s) if mirrors else None


def root_kind(c, result, bar: float, mirrors: bool,
              cfg: RootWaveConfig) -> tuple[str | None, str]:
    """('strong' | 'grid' | None, why) for a root's result (module doc, parts 2 and 3)."""
    if not cfg.enabled:
        return None, "root waves off"
    if not is_root(c):
        return None, "not a root"
    if result is None or result.status != "complete":
        return None, "no complete result"
    raw = usable_sharpe(result, mirrors)
    rn = risk_neutralized_sharpe(result)
    rn = rn if isinstance(rn, (int, float)) and rn > 0 else None
    if raw is not None and cfg.strong_fixes and raw >= cfg.strong_share * bar:
        if c.lever == SCAN_LEVER:
            # a field scan has no hypothesis: no blends (owner 2026-12-01); its field goes
            # to the Generator, and the scan itself gets only factor neutralizations
            return "grid", (f"usable Sharpe {raw:.2f} >= {cfg.strong_share:g} x bar {bar:g}, "
                            f"but a field scan has no hypothesis: neutralizations only")
        return "strong", f"usable Sharpe {raw:.2f} >= {cfg.strong_share:g} x bar {bar:g}"
    best = max([x for x in (raw, rn) if x is not None], default=None)
    if best is not None and cfg.grid_fixes and cfg.grid_levers \
            and best >= cfg.grid_share * bar:
        return "grid", (f"best Sharpe {best:.2f} (raw or risk-neutralized) >= "
                        f"{cfg.grid_share:g} x bar {bar:g}")
    return None, "too little signal"


# ---------------------------------------------------------------------------- field scan

def scan_tag(field_name: str) -> str:
    return f"[scan field={field_name}]"


def scanned_field(c) -> str | None:
    """The field a scan alpha tested (from its hypothesis tag)."""
    m = _TAG.search(getattr(c, "hypothesis", None) or "")
    return m.group(1) if m else None


def scan_results(outcomes: list[dict], region: str, delay: int) -> dict[str, float]:
    """{field: signed Sharpe of its scan in this market} (the strongest form by |Sharpe|)."""
    out: dict[str, float] = {}
    for row in outcomes:
        c, r = row["candidate"], row.get("result")
        if c.lever != SCAN_LEVER or c.region != region or c.delay != delay:
            continue
        f = scanned_field(c)
        if f is None or r is None or r.status != "complete" \
                or not isinstance(r.sharpe, (int, float)):
            continue
        if f not in out or abs(r.sharpe) > abs(out[f]):
            out[f] = float(r.sharpe)
    return out


def used_fields(outcomes: list[dict], region: str, delay: int, spec) -> set[str]:
    """Fields of every alpha of ours in this market (scans included: their field is
    measured)."""
    out: set[str] = set()
    for row in outcomes:
        c = row["candidate"]
        if c.region != region or c.delay != delay:
            continue
        if c.lever == SCAN_LEVER and (f := scanned_field(c)):
            out.add(f)
            continue
        try:
            out |= set(analyze(c.expression, spec).fields_used)
        except FastExprError:
            continue
    return out


def choose_fields(meta: Mapping[str, dict], spec, generator_config, taken: Collection[str],
                  cfg: ScanConfig, n: int) -> list[str]:
    """Up to ``n`` fields to scan in a market (module doc, part 1), datasets in turn."""
    if n <= 0 or not meta:
        return []
    base = set(spec.base_fields) | set(spec.groups)
    crowded, heavy = crowd_sets(dict(meta), generator_config, spec.base_fields)
    taken = set(taken)
    skip = [re.compile(p, re.IGNORECASE) for p in cfg.skip_descriptions]
    skip_id = [re.compile(p, re.IGNORECASE) for p in cfg.skip_names]
    facts = dataset_facts(dict(meta))
    by_ds: dict[str, list[str]] = {}
    for f, m in meta.items():
        m = m or {}
        if (f in base or f in taken or f in crowded or f in heavy
                or m.get("type") not in ("MATRIX", "VECTOR")
                or field_role(f, dict(meta), generator_config) != "signal"):
            continue
        cov = m.get("coverage")
        if isinstance(cov, (int, float)) and 0 < cov < cfg.min_coverage:
            continue
        desc = m.get("description") or ""
        if any(p.search(desc) for p in skip) or any(p.search(f) for p in skip_id):
            continue
        by_ds.setdefault(m.get("dataset") or "unknown", []).append(f)
    if not by_ds:
        return []

    def ds_key(ds: str) -> tuple:
        fa = facts.get(ds) or {}
        n_alphas = fa.get("alpha_count")
        thin = not isinstance(n_alphas, (int, float)) or n_alphas < cfg.min_dataset_alphas
        return (thin, -(fa.get("value_score") or 0), ds)

    def field_key(f: str) -> tuple:
        m = meta.get(f) or {}
        cov = m.get("coverage") if isinstance(m.get("coverage"), (int, float)) else 0.0
        n_alphas = m.get("alpha_count") if isinstance(m.get("alpha_count"), (int, float)) \
            else 0
        # used by a few BRAIN alphas (not crowded: those are out), then coverage, then the
        # less used
        return (n_alphas < cfg.min_field_alphas, -cov, n_alphas, f)

    order = sorted(by_ds, key=ds_key)
    for ds in order:
        by_ds[ds].sort(key=field_key)
    out: list[str] = []
    taken_per: dict[str, int] = {}
    # well-used datasets in turn first; thin ones only when those run out
    for group in ([d for d in order if not ds_key(d)[0]], [d for d in order if ds_key(d)[0]]):
        while len(out) < n:
            added = False
            for ds in group:
                if len(out) >= n:
                    break
                if taken_per.get(ds, 0) >= cfg.per_dataset or not by_ds[ds]:
                    continue
                out.append(by_ds[ds].pop(0))
                taken_per[ds] = taken_per.get(ds, 0) + 1
                added = True
            if not added:
                break
    return out


def scan_expressions(field_name: str, meta: Mapping[str, dict], cfg: ScanConfig) -> list[str]:
    """The scan forms for one field (VECTOR fields wrapped in ``vector_wrap``)."""
    m = meta.get(field_name) or {}
    inner = f"{cfg.vector_wrap}({field_name})" if m.get("type") == "VECTOR" else field_name
    return [form.replace("{f}", inner) for form in cfg.forms]


def scan_lines(scans: Mapping[str, float], meta: Mapping[str, dict], dataset: str | None,
               cfg: ScanConfig, known: Collection[str] | None = None,
               mirrors: bool = True) -> list[tuple[str, float]]:
    """(field, signed Sharpe) for the Generator: scanned fields with |Sharpe| >=
    ``show_min_sharpe``, the arm's dataset first, then strongest; at most ``show_max``.
    Where flips do not mirror (``mirrors`` False, CHN: short selling is restricted) only
    positive results are shown: the opposite of a negative field is not its mirror there."""
    rows = [(f, s) for f, s in scans.items()
            if abs(s) >= cfg.show_min_sharpe and (known is None or f in known)
            and (mirrors or s > 0)]
    rows.sort(key=lambda fs: ((meta.get(fs[0]) or {}).get("dataset") != dataset,
                              -abs(fs[1]), fs[0]))
    return rows[:cfg.show_max]

"""Sibling fields against BRAIN's CONCENTRATED_WEIGHT check (owner 2026-11-28).

AMR rescue 2026-11-28: the model39 lead read ``sector_value_momentum_rank_float_3`` and failed
CONCENTRATED_WEIGHT (0.61 against 0.10) in every child; truncation 0.02 changed nothing (same
numbers), ranking within sector did not clear it, but the same alpha on the sibling
``sector_value_momentum_rank_float`` passed with the same Sharpe (1.30 vs 1.31). Over AMR
memory the ``*_value_momentum_rank_float_3`` fields failed the check 10 of 11 times, their
siblings passed 5 of 5. A field can carry the concentration while a sibling with the same
meaning does not; no other lever changes the fields an alpha reads.

Method
1. Siblings: fields of the same dataset in the market's catalog whose ids have the same stem,
   the id with trailing ``variant_parts`` (``float``, ``int``) removed, and a digit only
   right after one of them. ``sector_value_momentum_rank``, ``_float`` and ``_float_3`` are
   one family; ``global_value_momentum_rank`` is another (different stem); ``..._skew_60`` and
   ``..._skew_20`` are not siblings (a bare trailing digit is a horizon or an item).
2. Evidence per field, from memory in the alpha's market (region, delay): each complete
   result of an alpha that reads the field counts as a concentration fail (BRAIN's
   CONCENTRATED_WEIGHT FAIL, or a WARNING beyond its limit) or a pass (BRAIN's PASS).
3. The field swapped: among the alpha's fields with siblings, the one with the most fails
   that also fails more often than it passes (at least ``min_fails``), counted only over
   alphas that read that field alone (base fields and groups aside). Counting every alpha
   that reads it blamed partners' failures on the field (IND 2026-11-28:
   ``industry_value_momentum_rank_float`` alphas failed the check because of their analyst
   partners; the swap to ``industry_value_momentum_rank`` gave identical numbers). Its
   replacement, among
   siblings that do not fail more often than they pass, the one with the best record (passes
   minus fails), then fewer BRAIN alphas (less crowded). Every occurrence is replaced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .evaluator import warnings_beyond_limit
from .fastexpr import FastExprError, FastExprSpec, analyze

SIBLING_LEVER = "swap_sibling_field"
CHECK = "CONCENTRATED_WEIGHT"
DEFAULT_VARIANT_PARTS = ("float", "int")


@dataclass(frozen=True)
class Record:
    fails: int = 0
    passes: int = 0

    @property
    def bad(self) -> bool:
        return self.fails > self.passes


def stem(field: str, variant_parts: Iterable[str] = DEFAULT_VARIANT_PARTS) -> str:
    """The id without trailing variant parts, and a digit only right after one (``_float_3``);
    at least two parts are kept. A bare trailing digit is not stripped: in the catalogs it
    names a horizon or an item (``implied_volatility_mean_skew_60`` vs ``_20``,
    ``fnd93_tax_accruals_12`` vs ``_22``), a different signal, not a sibling."""
    parts, variants = field.split("_"), set(variant_parts)
    while len(parts) > 2:
        if parts[-1] in variants:
            parts.pop()
        elif parts[-1].isdigit() and parts[-2] in variants and len(parts) > 3:
            parts.pop()
        else:
            break
    return "_".join(parts)


def siblings(field: str, meta: Mapping[str, dict],
             variant_parts: Iterable[str] = DEFAULT_VARIANT_PARTS) -> list[str]:
    ds = (meta.get(field) or {}).get("dataset")
    if not ds:
        return []
    s = stem(field, variant_parts)
    return sorted(f for f, m in meta.items()
                  if f != field and (m or {}).get("dataset") == ds
                  and stem(f, variant_parts) == s)


def verdict(result) -> bool | None:
    """True = passed BRAIN's concentration check, False = failed it (FAIL, or WARNING beyond
    its limit), None = not reported."""
    if result is None or result.status != "complete":
        return None
    ok = (result.checks or {}).get(CHECK)
    if ok is not None:
        return bool(ok)
    return False if warnings_beyond_limit(result, ((CHECK, "above"),)) else None


def records(outcomes: list[dict], region: str, delay: int, spec: FastExprSpec, *,
            alone: bool = False) -> dict[str, Record]:
    """{field: Record} over memory's complete results in one market (method step 2). With
    ``alone``, only alphas that read no other field (base fields and groups aside): the
    field's own record, not its partners'."""
    skip = set(spec.base_fields) | set(spec.groups)
    out: dict[str, list[int]] = {}
    for o in outcomes:
        c, r = o["candidate"], o.get("result")
        if (c.region, c.delay) != (region, delay):
            continue
        v = verdict(r)
        if v is None:
            continue
        try:
            fields = analyze(c.expression, spec).fields_used
        except FastExprError:
            continue
        own = set(fields) - skip
        if alone and len(own) != 1:
            continue
        for f in own:
            x = out.setdefault(f, [0, 0])
            x[0 if v is False else 1] += 1
    return {f: Record(a, b) for f, (a, b) in out.items()}


def choose(fields: Iterable[str], meta: Mapping[str, dict], recs: Mapping[str, Record], *,
           alone: Mapping[str, Record] | None = None, min_fails: int = 1,
           variant_parts: Iterable[str] = DEFAULT_VARIANT_PARTS
           ) -> tuple[str, str, str] | None:
    """(field, sibling, reason) to swap (method step 3), or None. The field is judged on
    ``alone`` (alphas reading only that field) when given, else on ``recs``; siblings on
    ``recs``."""
    best = None
    judged = recs if alone is None else alone
    for f in sorted(set(fields)):
        rf = judged.get(f, Record())
        if rf.fails < min_fails or not rf.bad:
            continue
        opts = []
        for s in siblings(f, meta, variant_parts):
            rs = recs.get(s, Record())
            if rs.bad:
                continue
            alphas = (meta.get(s) or {}).get("alpha_count") or 0
            opts.append((-(rs.passes - rs.fails), alphas, s, rs))
        if not opts:
            continue
        _, _, s, rs = min(opts)
        key = (-rf.fails, f)
        if best is None or key < best[0]:
            why = (f"{f} failed {CHECK} in {rf.fails} of {rf.fails + rf.passes} alphas "
                   f"{'reading only it ' if alone is not None else ''}in this market; "
                   f"sibling {s} in {rs.fails} of {rs.fails + rs.passes}")
            best = (key, (f, s, why))
    return best[1] if best else None

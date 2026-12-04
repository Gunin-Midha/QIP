"""Repair Agent: applies a playbook lever to a candidate and returns the repaired child.

``repair.py`` only says which lever comes next. This module carries it out.

Method
1. Levers come from the playbook for the decision's failure class, skipping any lever
   already applied along the parent chain (``MemoryStore.lineage_levers``). Their order is
   learned (lever_stats.py): what each lever did in past repairs, read from memory at
   every repair, ranks the levers, and a lever that also addresses another class the alpha
   fails (a failed gate, or BRAIN's own failed check such as CONCENTRATED_WEIGHT) ranks
   higher. With no evidence the playbook order is kept.
2. Each lever is tried until one applies. A lever that does not apply (decay already at
   the target, no time-series window to lengthen, operator not in the spec) is skipped
   with a note.
3. Mechanical levers rewrite the parsed expression or the settings, with no model:

   ==================  ===========================================================
   increase_decay      decay -> step.to, if the current decay is lower
   speed_up            decay -> step.decay_to and smoothing windows (step.operators,
                       default ts_decay_linear and ts_mean) -> step.window_to, where
                       larger: a signal priced faster than it is traded fades in the
                       recent years (DEU analyst rescues, 2026-11-14)
   tighten_truncation  truncation -> step.to, if the current truncation is higher
   lengthen_ts_window  every integer window (2nd positional argument of a ts_* call)
                       multiplied by step.factor
   wrap_in_smoothing   final expression -> step.operator(expr, step.window)
   hump                final expression -> hump(expr, hump=step.threshold)
   rank_transform      final expression -> rank(expr), unless it already is one
   volatility_scale    final expression -> expr / ts_std_dev(returns, step.window)
   flip_sign           final expression -> -expr, only when BRAIN's Sharpe is negative
   set_neutralization  neutralization -> step.to, if the current one is coarser
                       (NONE < MARKET < SECTOR < INDUSTRY < SUBINDUSTRY)
   backfill_fields     every datafield outside base_fields -> ts_backfill(f, step.lookback)
                       (sparse data leaves few names with values, which concentrates
                       weight and hurts the larger-cap sub-universe)
   liquidity_tilt      final expression -> expr * rank(step.field), tilting weight to
                       liquid names (sub-universe test)
   size_tilt           final expression -> expr * (step.offset + rank(step.field)),
                       uncentred (sub-universe test; field cap by default)
   tilt_base_part      blend A + w * B -> A * (step.offset + rank(step.field)) + w * B
                       (the size tilt on the base part only; 2026-12-01)
   winsorize           final expression -> winsorize(expr, std=step.std)
   change_universe     universe -> step.to if it is a smaller universe of the alpha's
                       region, else the region's next smaller one
                       (UNIVERSE_ORDER_BY_REGION; regions not listed: never)
   neutralize_<name>   neutralization -> NAME (STATISTICAL, CROWDING,
                       REVERSION_AND_MOMENTUM, FAST, SLOW, SLOW_AND_FAST, COUNTRY),
                       when the region allows it and the alpha does not use it
   relative_price_change  ts_delta(price, n) -> divide(ts_delta(price, n),
                       ts_delay(price, n)) for price fields (step.fields): the n-day
                       return, not a change in currency units
   ==================  ===========================================================

   Only the final statement is rewritten; ``name = ...;`` statements are kept.

   A combination ``combo:a+b+c`` applies mechanical levers a, b and c in order, each with
   its step from ``step[a]`` or else from its first listing in the playbook. A part that
   does not apply (already backfilled, already ranked, decay already there) is skipped
   with a note; the combination does not apply only when no part does. Combinations come
   from the playbook or are learned: one
   that fixed or improved a class before is offered for that class (lever_stats.py).
4. ``blend_other_dataset`` (production correlation): the model writes only a partner
   signal, from a shortlist of fields of other datasets in the alpha's market (not
   price/volume or risk-model loadings, not crowded, not id/time fields; ordered by match to
   step.topics); ``build_blend`` then returns
   (rank(alpha) + step.weight * rank(partner), 0.5 where the partner is missing), with a
   size/liquidity tilt kept outside. The partner must use a listed field.
   Any other lever (orthogonalize_against_pool, restrict_to_liquid_fields, model_repair,
   or one added to the playbook later) goes to the model with the metrics, every class
   the alpha fails, the lever, the past repairs of this class that worked (from memory)
   and, for orthogonalization, the pool's expressions. Its expression passes through
   ``fastexpr.analyze`` like everything the Generator writes. The metrics it sees include
   BRAIN's failed checks with value and limit and BRAIN's risk-neutralized stats, and the
   past repairs from the alpha's own region come first. It may also set decay and
   neutralization (validated; bad values are ignored with a note). An invalid reply means
   the lever does not apply. The prompts (with per-lever instructions) are in prompts.py.
5. The child gets ``parent_id``, ``generation + 1`` and ``lever`` (``assign_lineage``) and
   the id ``<parent id>_r<generation>``. Exactly one lever per repair. ``variants``
   instead returns one child per applicable lever (ids ``..._r<generation><a, b, ...>``),
   for rescuing an alpha by hand with ``cli repair``.
6. Feasibility (feasibility.py, owner 2026-11-27): a lever that cannot close the alpha's gap
   by our own measurements (mechanical levers on a Sharpe gap above
   ``max_mechanical_sharpe_gain``, a tilt or smaller universe when the sub-universe Sharpe
   alone cannot support a passing alpha, a blend onto an alpha with no large-cap part) is
   left out of the wave with a note. When parts of the alpha were measured alone,
   ``drop_weak_legs`` (mechanical) and ``reweight_legs`` (model) go before every other fix;
   a blend that fails sub-universe gets its partner tested alone when it never was; a
   revision-breadth dataset never measured alone in the market is tested alone before it is
   blended.
"""

from __future__ import annotations

import dataclasses
import random
import string
from dataclasses import dataclass, field
from typing import Collection, Mapping

from . import blend_planner
from . import breadth
from . import blend_check, feasibility
from .evaluator import COST_FLIP, FACTOR_FIRST, SIGN_FIRST
from .fastexpr import (Assign, Binary, Call, ComplexityLimits, FastExprError, FastExprSpec,
                       Name, Num, Unary, analyze, catalog, catalog_for, parse, render)
from .generator import (GenerationError, ask_json, crowded_fields, dataset_category, field_role,
                        heavily_used)
from .lever_stats import (PINNED_LAST, LeverStats, RepairLearningConfig, combo_parts,
                          distance, failing_classes, mechanical_only, wave_size,
                          family_budget, needs, rank_levers, repair_events,
                          successful_examples)
from .llm import LLMClient, ModelDown
from . import legs
from .legs import DROP_LEVER, LEG_LEVER, RECIPE_LEVER, REWEIGHT_LEVER
from . import siblings
from .siblings import SIBLING_LEVER
from .memory import MemoryStore
from .pool import Pool
from .prompts import repair_system, repair_user
from .repair import Lever, Playbook
from .research_loop import assign_lineage, lineage_members, lineage_root
from . import power_pool
from .schemas import (POWER_POOL, SHORT_RESTRICTED_REGIONS, CandidateRecord, DecisionRecord, ResultRecord,
                      SchemaError,
                      experiment_hash, neutralizations_for, normalize_expression)

MODEL_LEVERS_NOTE = "lever has no mechanical rewrite; the model was asked"

class LeverNotApplicable(Exception):
    pass


@dataclass
class RepairOutcome:
    parent_id: str
    child: CandidateRecord | None = None
    lever: str | None = None
    notes: list[str] = field(default_factory=list)
    llm_calls: int = 0
    children: list[CandidateRecord] = field(default_factory=list)   # a wave (repair_wave)


# the neutralization behind BRAIN's risk-neutralized stats (BRAIN's guide: "Risk-handled
# performance: simulates using SLOW_AND_FAST neutralization")
RISK_HANDLED_LEVER = "neutralize_slow_and_fast"

# what kind of change a lever makes: a wave tries one lever of each kind before a second of
# any kind, so its fixes are different ideas, not near copies (model levers: their own kind)
LEVER_KINDS = {
    "increase_decay": "smoothing", "speed_up": "smoothing", "lengthen_ts_window": "smoothing",
    "wrap_in_smoothing": "smoothing", "hump": "smoothing",
    "rank_transform": "shape", "winsorize": "shape", "volatility_scale": "shape",
    "relative_price_change": "shape", "emphasize_tails": "shape",
    "tighten_truncation": "shape",
    "set_neutralization": "neutralization",
    "change_universe": "universe", "liquidity_tilt": "universe", "size_tilt": "universe",
    "tilt_base_part": "universe",
    "backfill_fields": "data", "flip_sign": "sign",
    RECIPE_LEVER: "blend", DROP_LEVER: "parts", SIBLING_LEVER: "data",
}


def lever_kind(name: str) -> str:
    if name.startswith("neutralize_"):
        return "neutralization"
    if combo_parts(name):
        return "combination"
    return LEVER_KINDS.get(name, name)


# ---------------------------------------------------------------------------
# mechanical levers
# ---------------------------------------------------------------------------

def _final(cand: CandidateRecord) -> tuple[tuple, object]:
    try:
        stmts = parse(cand.expression)
    except FastExprError as exc:
        raise LeverNotApplicable(f"expression does not parse: {exc}") from exc
    return stmts[:-1], stmts[-1]


def _with_final(cand: CandidateRecord, new_final) -> CandidateRecord:
    head, _ = _final(cand)
    return dataclasses.replace(cand, expression=render(head + (new_final,)))


def _need_op(spec: FastExprSpec, name: str) -> None:
    if name not in spec.operators:
        raise LeverNotApplicable(f"operator {name!r} is not in the operator list")


def _num(value) -> Num:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LeverNotApplicable(f"lever step value {value!r} is not a number")
    return Num(repr(value) if isinstance(value, float) else str(value))


def _increase_decay(c, step, spec, result=None):
    to = step.get("to")
    if not isinstance(to, int) or isinstance(to, bool):
        raise LeverNotApplicable("increase_decay needs an integer step.to")
    if c.decay >= to:
        raise LeverNotApplicable(f"decay is already {c.decay} (target {to})")
    return dataclasses.replace(c, decay=to)


def _shorten(node, ops, to: int, changed: list):
    if isinstance(node, Call):
        args = [_shorten(a, ops, to, changed) for a in node.args]
        if node.name in ops and len(args) >= 2 and isinstance(args[1], Num) \
                and args[1].text.isdigit() and int(args[1].text) > to:
            args[1] = Num(str(to))
            changed.append(node.name)
        kwargs = tuple((k, _shorten(v, ops, to, changed)) for k, v in node.kwargs)
        return Call(node.name, tuple(args), kwargs)
    if isinstance(node, Unary):
        return Unary(node.op, _shorten(node.operand, ops, to, changed))
    if isinstance(node, Binary):
        return Binary(node.op, _shorten(node.left, ops, to, changed),
                      _shorten(node.right, ops, to, changed))
    if isinstance(node, Assign):
        return Assign(node.name, _shorten(node.value, ops, to, changed))
    return node


def _speed_up(c, step, spec, result=None):
    decay_to, window_to = step.get("decay_to"), step.get("window_to")
    ops = tuple(step.get("operators") or ("ts_decay_linear", "ts_mean"))
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
               for v in (decay_to, window_to)) or window_to < 1:
        raise LeverNotApplicable("speed_up needs integer step.decay_to >= 0 and window_to >= 1")
    changed: list = []
    new = tuple(_shorten(s, ops, window_to, changed) for s in parse(c.expression))
    decay = min(c.decay, decay_to)
    if not changed and decay == c.decay:
        raise LeverNotApplicable(f"decay {c.decay} and smoothing windows already at most "
                                 f"{decay_to} / {window_to}")
    return dataclasses.replace(c, expression=render(new) if changed else c.expression,
                               decay=decay)


def _tighten_truncation(c, step, spec, result=None):
    to = step.get("to")
    if isinstance(to, bool) or not isinstance(to, (int, float)) or not 0 < to <= 1:
        raise LeverNotApplicable("tighten_truncation needs step.to in (0, 1]")
    if c.truncation <= to:
        raise LeverNotApplicable(f"truncation is already {c.truncation} (target {to})")
    return dataclasses.replace(c, truncation=float(to))


def _lengthen(node, factor: int, changed: list):
    if isinstance(node, Call):
        args = [_lengthen(a, factor, changed) for a in node.args]
        if node.name.startswith("ts_") and len(args) >= 2 and isinstance(args[1], Num) \
                and args[1].text.isdigit():
            args[1] = Num(str(int(args[1].text) * factor))
            changed.append(node.name)
        kwargs = tuple((k, _lengthen(v, factor, changed)) for k, v in node.kwargs)
        return Call(node.name, tuple(args), kwargs)
    if isinstance(node, Unary):
        return Unary(node.op, _lengthen(node.operand, factor, changed))
    if isinstance(node, Binary):
        return Binary(node.op, _lengthen(node.left, factor, changed),
                      _lengthen(node.right, factor, changed))
    if isinstance(node, Assign):
        return Assign(node.name, _lengthen(node.value, factor, changed))
    return node


def _lengthen_ts_window(c, step, spec, result=None):
    factor = step.get("factor")
    if not isinstance(factor, int) or isinstance(factor, bool) or factor < 2:
        raise LeverNotApplicable("lengthen_ts_window needs an integer step.factor >= 2")
    stmts = parse(c.expression)
    changed: list = []
    new = tuple(_lengthen(s, factor, changed) for s in stmts)
    if not changed:
        raise LeverNotApplicable("no integer time-series window to lengthen")
    return dataclasses.replace(c, expression=render(new))


def _wrap_in_smoothing(c, step, spec, result=None):
    op, window = step.get("operator", "ts_mean"), step.get("window")
    _need_op(spec, op)
    return _with_final(c, Call(op, (_final(c)[1], _num(window)), ()))


def _hump(c, step, spec, result=None):
    _need_op(spec, "hump")
    return _with_final(c, Call("hump", (_final(c)[1],), (("hump", _num(step.get("threshold"))),)))


RANK_SHAPED = ("rank", "group_rank")


def _rank_shaped(node, env: dict, seen: frozenset = frozenset()) -> bool:
    """The value is already ranks: a rank/group_rank call, or a sum, difference or constant
    multiple of rank-shaped parts (variables followed through their assignments). Ranking
    such a value again changes almost nothing (run rs20261126082238: rank(rank(a) + 0.5 *
    rank(b)) gave Sharpe 1.25 / fitness 0.97, the same as without it)."""
    if isinstance(node, Call):
        return node.name in RANK_SHAPED
    if isinstance(node, Unary):
        return node.op == "-" and _rank_shaped(node.operand, env, seen)
    if isinstance(node, Name):
        if node.name in seen or node.name not in env:
            return False
        return _rank_shaped(env[node.name], env, seen | {node.name})
    if isinstance(node, Binary):
        if node.op in ("+", "-"):
            return _rank_shaped(node.left, env, seen) and _rank_shaped(node.right, env, seen)
        if node.op == "*":
            return (isinstance(node.left, Num) and _rank_shaped(node.right, env, seen)) or \
                   (isinstance(node.right, Num) and _rank_shaped(node.left, env, seen))
        if node.op == "/":
            return isinstance(node.right, Num) and _rank_shaped(node.left, env, seen)
    return False


def _rank_transform(c, step, spec, result=None):
    _need_op(spec, "rank")
    head, final = _final(c)
    env = {s.name: s.value for s in head if isinstance(s, Assign)}
    if _rank_shaped(final, env):   # rank(-rank(x)) = -rank(x); rank(rank(a) + rank(b)) ~ same
        raise LeverNotApplicable("expression is already ranks (rank/group_rank or a "
                                 "combination of them)")
    return _with_final(c, Call("rank", (final,), ()))


def _emphasize_tails(c, step, spec, result=None):
    """signed_power(rank(x) - 0.5, power): more weight on the strongest views, less on the
    middle, so the same ideas earn more per unit of turnover. For a fitness failure whose
    weak part is returns (feasibility.returns_weak; failure review 2026-11-27: e.g. EUR
    Sharpe 1.99 / fitness 0.82 at returns 3.85%, turnover 23%, where every fitness lever only
    cut turnover). An expression that is already ranks is centred as it is."""
    _need_op(spec, "signed_power")
    power = step.get("power", 2)
    head, final = _final(c)
    if isinstance(final, Call) and final.name == "signed_power":
        raise LeverNotApplicable("expression is already a signed_power(...)")
    env = {s.name: s.value for s in head if isinstance(s, Assign)}
    if not _rank_shaped(final, env):
        _need_op(spec, "rank")
        final = Call("rank", (final,), ())
    return _with_final(c, Call("signed_power", (Binary("-", final, Num("0.5")), _num(power)), ()))


def _volatility_scale(c, step, spec, result=None):
    _need_op(spec, "ts_std_dev")
    if "returns" not in spec.base_fields:
        raise LeverNotApplicable("'returns' is not a base field")
    vol = Call("ts_std_dev", (Name("returns"), _num(step.get("window"))), ())
    return _with_final(c, Binary("/", _final(c)[1], vol))


def _flip_sign(c, step, spec, result=None):
    if result is None or result.sharpe is None:
        raise LeverNotApplicable("needs BRAIN's Sharpe to know the sign")
    if result.sharpe >= 0:
        raise LeverNotApplicable(f"Sharpe {result.sharpe} is not negative")
    if c.region in SHORT_RESTRICTED_REGIONS and not (step or {}).get("allow_restricted"):
        raise LeverNotApplicable(f"short selling is restricted in {c.region}: the opposite "
                                 f"alpha does not flip the performance")
    final = _final(c)[1]
    if isinstance(final, Unary) and final.op == "-":
        return _with_final(c, final.operand)
    return _with_final(c, Unary("-", final))


# coarse -> fine; a repair only moves to a finer group. The factor neutralizations
# (STATISTICAL, CROWDING, ...; consultant level) and COUNTRY are not on this scale: each has
# its own lever, neutralize_<name> (below), so the learner scores each one apart.
NEUTRALIZATION_ORDER = ("NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY")
# large -> small per region, only where the sizes are known from the names (TOP<n>;
# TOPSP500 and TOPCS1600 are index universes of about that size; MINVOL10M is the more
# liquid subset of MINVOL1M). Regions not listed have no change_universe.
UNIVERSE_ORDER_BY_REGION = {
    "USA": ("TOP3000", "TOP2000", "TOP1000", "TOP500", "TOPSP500", "TOP200"),
    "EUR": ("TOP2500", "TOPCS1600", "TOP1200", "TOP800", "TOP400"),
    "JPN": ("TOP1600", "TOP1200"),
    "ASI": ("MINVOL1M", "MINVOL10M"),
}
UNIVERSE_ORDER = UNIVERSE_ORDER_BY_REGION["USA"]


COMBINE_LEVER = "combine_fixes"
JAPAN_CHECK = "LOW_ASI_JPN_SHARPE"   # class japan: drop_weak_legs judges parts on it
SETTING_KEYS = ("neutralization", "decay", "truncation", "universe")


def _settings_change(before: CandidateRecord, after: CandidateRecord) -> dict:
    return {k: getattr(after, k) for k in SETTING_KEYS if getattr(after, k) != getattr(before, k)}


def _expr_changed(before: CandidateRecord, after: CandidateRecord) -> bool:
    return normalize_expression(after.expression) != normalize_expression(before.expression)


def _set_neutralization(c, step, spec, result=None):
    to = step.get("to")
    if isinstance(to, list):
        # the first target finer than the alpha's and allowed in its region
        # (sub_universe: NONE -> SECTOR, the setting of both accepted IND blends)
        for t in to:
            try:
                return _set_neutralization(c, {**step, "to": t}, spec, result)
            except LeverNotApplicable:
                continue
        raise LeverNotApplicable(f"no neutralization in {to} is finer than {c.neutralization}")
    if to not in NEUTRALIZATION_ORDER:
        raise LeverNotApplicable(f"set_neutralization needs step.to in {list(NEUTRALIZATION_ORDER)}")
    if to not in neutralizations_for(c.region):
        raise LeverNotApplicable(f"neutralization {to} is not allowed in {c.region}")
    if c.neutralization not in NEUTRALIZATION_ORDER:
        raise LeverNotApplicable(f"neutralization {c.neutralization} is not on the group scale")
    if NEUTRALIZATION_ORDER.index(c.neutralization) >= NEUTRALIZATION_ORDER.index(to):
        raise LeverNotApplicable(f"neutralization is already {c.neutralization} (target {to})")
    if to != "MARKET" and legs.already_grouped(c.expression, to, spec):
        raise LeverNotApplicable(f"every part is already ranked or neutralized by "
                                 f"{to.lower()} in the expression; {to} would change nothing")
    return dataclasses.replace(c, neutralization=to)


def _change_universe(c, step, spec, result=None):
    """universe -> step.to when it is a smaller universe of the alpha's region; otherwise
    (step.to is another region's, or not given) the next smaller one in the region."""
    order = UNIVERSE_ORDER_BY_REGION.get(c.region)
    if not order or c.universe not in order:
        raise LeverNotApplicable(f"no known smaller universe than {c.universe} in {c.region}")
    at = order.index(c.universe)
    to = step.get("to")
    if to in order:
        if order.index(to) <= at:
            raise LeverNotApplicable(f"universe {c.universe} is not larger than {to}")
    elif at + 1 < len(order):
        to = order[at + 1]
    else:
        raise LeverNotApplicable(f"{c.universe} is already the smallest known in {c.region}")
    return dataclasses.replace(c, universe=to)


def _neutralize_to(target: str):
    """Lever ``neutralize_<target>``: neutralization -> target, when the region allows it
    and the alpha does not use it already. The step is unused."""
    def lever(c, step, spec, result=None):
        if target not in neutralizations_for(c.region):
            raise LeverNotApplicable(f"neutralization {target} is not allowed in {c.region}")
        if c.neutralization == target:
            raise LeverNotApplicable(f"neutralization is already {target}")
        return dataclasses.replace(c, neutralization=target)
    return lever


# one lever per neutralization off the group scale (consultant level, 2026-11-10)
NEUTRALIZE_LEVERS = {f"neutralize_{n.lower()}": n for n in (
    "STATISTICAL", "CROWDING", "REVERSION_AND_MOMENTUM", "FAST", "SLOW", "SLOW_AND_FAST",
    "COUNTRY")}


def _backfill(node, spec, variables: set, lookback: Num, changed: list):
    if isinstance(node, Name):
        n = node.name
        if n in variables or n in spec.groups or n in spec.constants or n in spec.base_fields:
            return node
        changed.append(n)
        return Call("ts_backfill", (node, lookback), ())
    if isinstance(node, Call):
        # already filled: ts_backfill, or group_backfill (run rs20261126060436: wrapping a
        # field inside group_backfill in ts_backfill gave BRAIN the same numbers again)
        if node.name in ("ts_backfill", "group_backfill"):
            return node
        return Call(node.name, tuple(_backfill(a, spec, variables, lookback, changed)
                                     for a in node.args),
                    tuple((k, _backfill(v, spec, variables, lookback, changed))
                          for k, v in node.kwargs))
    if isinstance(node, Unary):
        return Unary(node.op, _backfill(node.operand, spec, variables, lookback, changed))
    if isinstance(node, Binary):
        return Binary(node.op, _backfill(node.left, spec, variables, lookback, changed),
                      _backfill(node.right, spec, variables, lookback, changed))
    return node


def _backfill_fields(c, step, spec, result=None):
    _need_op(spec, "ts_backfill")
    lookback = _num(step.get("lookback"))
    stmts, variables, changed, out = parse(c.expression), set(), [], []
    for st in stmts:
        if isinstance(st, Assign):
            out.append(Assign(st.name, _backfill(st.value, spec, variables, lookback, changed)))
            variables.add(st.name)
        else:
            out.append(_backfill(st, spec, variables, lookback, changed))
    if not changed:
        raise LeverNotApplicable("no datafield outside base_fields, or all already backfilled")
    return dataclasses.replace(c, expression=render(tuple(out)))


def _relative(node, fields: set, changed: list):
    if isinstance(node, Call):
        if (node.name == "ts_delta" and len(node.args) == 2 and isinstance(node.args[0], Name)
                and node.args[0].name in fields):
            changed.append(node.args[0].name)
            return Call("divide", (node, Call("ts_delay", node.args, ())), ())
        if node.name == "divide":   # already a ratio: leave it as written
            return node
        return Call(node.name, tuple(_relative(a, fields, changed) for a in node.args),
                    tuple((k, _relative(v, fields, changed)) for k, v in node.kwargs))
    if isinstance(node, Unary):
        return Unary(node.op, _relative(node.operand, fields, changed))
    if isinstance(node, Binary):
        return Binary(node.op, _relative(node.left, fields, changed),
                      _relative(node.right, fields, changed))
    return node


def _relative_price_change(c, step, spec, result=None):
    """ts_delta(price, n) -> divide(ts_delta(price, n), ts_delay(price, n)): the n-day
    return instead of a change in currency units, so expensive stocks stop dominating
    the cross-section (BRAIN's UNITS warning on a price change mixed with a unitless
    field; IND alpha 2026-11-23)."""
    _need_op(spec, "divide")
    _need_op(spec, "ts_delay")
    fields = set(step.get("fields") or ("close", "open", "high", "low", "vwap"))
    stmts, changed, out = parse(c.expression), [], []
    for st in stmts:
        if isinstance(st, Assign):
            out.append(Assign(st.name, _relative(st.value, fields, changed)))
        else:
            out.append(_relative(st, fields, changed))
    if not changed:
        raise LeverNotApplicable("no ts_delta of a price field in currency units")
    return dataclasses.replace(c, expression=render(tuple(out)))


def _liquidity_tilt(c, step, spec, result=None):
    _need_op(spec, "rank")
    fld = step.get("field", "adv20")
    if fld not in spec.base_fields:
        raise LeverNotApplicable(f"{fld!r} is not a base field")
    tilt = Call("rank", (Name(fld),), ())
    final = _final(c)[1]
    if isinstance(final, Binary) and final.op == "*" and final.right == tilt:
        raise LeverNotApplicable(f"expression is already tilted by rank({fld})")
    return _with_final(c, Binary("*", final, tilt))


def _tilted_by(node, fld: str) -> bool:
    """``node`` contains rank(fld)."""
    if isinstance(node, Call):
        if node.name == "rank" and node.args == (Name(fld),):
            return True
        return any(_tilted_by(a, fld) for a in node.args)
    if isinstance(node, Binary):
        return _tilted_by(node.left, fld) or _tilted_by(node.right, fld)
    if isinstance(node, Unary):
        return _tilted_by(node.operand, fld)
    return False


def _size_tilt(c, step, spec, result=None):
    """final -> final * (offset + rank(field)): weights rise from offset (smallest) to
    offset + 1 (largest), uncentred. In the EUR reversal rescues (2026-11-15) the
    sub-universe Sharpe / full Sharpe ratio went 0.43 (no tilt) -> 0.50 (offset 0.5) ->
    0.54 (0.25), against BRAIN's cutoff of about 0.52; a traded-value tilt cost fitness and
    the recent years, and centring the rank first lowered the ratio to 0.44."""
    _need_op(spec, "rank")
    fld, offset = step.get("field", "cap"), step.get("offset", 0.5)
    if fld not in spec.base_fields:
        raise LeverNotApplicable(f"{fld!r} is not a base field")
    final = _final(c)[1]
    if isinstance(final, Binary) and final.op == "*" and _tilted_by(final.right, fld):
        raise LeverNotApplicable(f"expression is already tilted by rank({fld})")
    tilt = Binary("+", _num(offset), Call("rank", (Name(fld),), ()))
    return _with_final(c, Binary("*", final, tilt))


def _tilt_base_part(c, step, spec, result=None):
    """A blend (build_blend shape ``A + w * B``) with the size tilt on its base part A only:
    ``A * (offset + rank(cap)) + w * B``. For an alpha whose base earns in small caps and
    whose partner spreads across sizes: the whole-alpha tilt cut the EUR low-vol/value base
    from Sharpe 1.78 to 0.82 (2026-11-27), while the breadth partner needs no tilt."""
    _need_op(spec, "rank")
    if legs.blend_partner(c.expression, spec) is None:
        raise LeverNotApplicable("not a blend (A + w * partner)")
    fld, offset = step.get("field", "cap"), step.get("offset", 0.25)
    if fld not in spec.base_fields:
        raise LeverNotApplicable(f"{fld!r} is not a base field")
    head, final = _final(c)
    outer = None
    if isinstance(final, Binary) and final.op == "*" and not (
            isinstance(final.left, Binary) and final.left.op == "*"):
        final, outer = final.left, final.right
    if not (isinstance(final, Binary) and final.op == "+"):
        raise LeverNotApplicable("the blend's final value is not A + w * B")
    base = final.left
    if isinstance(base, Binary) and base.op == "*" and _tilted_by(base.right, fld):
        raise LeverNotApplicable(f"the base part is already tilted by rank({fld})")
    tilt = Binary("+", _num(offset), Call("rank", (Name(fld),), ()))
    new = Binary("+", Binary("*", base, tilt), final.right)
    return _with_final(c, Binary("*", new, outer) if outer is not None else new)


def _winsorize(c, step, spec, result=None):
    _need_op(spec, "winsorize")
    final = _final(c)[1]
    if isinstance(final, Call) and final.name == "winsorize":
        raise LeverNotApplicable("expression is already a winsorize(...)")
    return _with_final(c, Call("winsorize", (final,), (("std", _num(step.get("std", 4))),)))


MECHANICAL = {
    "relative_price_change": _relative_price_change,
    "increase_decay": _increase_decay,
    "speed_up": _speed_up,
    "tighten_truncation": _tighten_truncation,
    "lengthen_ts_window": _lengthen_ts_window,
    "wrap_in_smoothing": _wrap_in_smoothing,
    "hump": _hump,
    "rank_transform": _rank_transform,
    "emphasize_tails": _emphasize_tails,
    "volatility_scale": _volatility_scale,
    "flip_sign": _flip_sign,
    "set_neutralization": _set_neutralization,
    "backfill_fields": _backfill_fields,
    "liquidity_tilt": _liquidity_tilt,
    "size_tilt": _size_tilt,
    "tilt_base_part": _tilt_base_part,
    "winsorize": _winsorize,
    "change_universe": _change_universe,
    **{name: _neutralize_to(target) for name, target in NEUTRALIZE_LEVERS.items()},
}


# ---------------------------------------------------------------------------
# blend_other_dataset: new information against PROD_CORRELATION
# ---------------------------------------------------------------------------
# In the EUR reversal rescues (2026-11-15) changing the peer group, tilt, horizon or
# neutralization kept production correlation at 0.70-0.76; only blending in a signal from
# another dataset lowered it, by 0.02 at a third of the weight and 0.09 at half (0.739 ->
# 0.645, accepted). The model writes only the partner signal from a shortlist of fields of
# other datasets in the alpha's market; the blend itself is built here, so its shape is
# fixed: both parts ranked (within the alpha's group when it has one), a stock without a
# partner value gets the neutral 0.5, and a size/liquidity tilt on the alpha stays outside.

BLEND_LEVER = "blend_other_dataset"
PROD_CLASS = "prod_correlation"


def tried_partners(candidate: CandidateRecord, outcomes: list[dict], spec: FastExprSpec,
                   limit: int = 8) -> list[str]:
    """Partners already blended into this alpha's lineage, with what BRAIN measured: one line
    per blend (expressions holding build_blend's ``blend_bf``), its fields beyond the lineage
    root's, then PROD_CORRELATION, Sharpe and fitness. Lets the model pick a different
    partner when a lineage blends again (owner 2026-11-25: a production-correlation failure
    always gets a model call)."""
    cands = {r["candidate"].candidate_id: r["candidate"] for r in outcomes}
    root = lineage_root(candidate.candidate_id, cands)
    try:
        base = expression_fields(cands[root].expression, spec) if root in cands else set()
    except FastExprError:
        base = set()
    lines = []
    for row in lineage_members(outcomes, root):
        c, r = row["candidate"], row["result"]
        if "blend_bf" not in c.expression or r is None or r.status != "complete":
            continue
        try:
            fields = sorted(expression_fields(c.expression, spec) - base - set(spec.base_fields))
        except FastExprError:
            continue
        prod = ((r.check_values or {}).get("PROD_CORRELATION") or {}).get("value")
        lines.append(f"{', '.join(fields) or '(no new fields)'} -> production correlation "
                     f"{prod if prod is not None else 'not measured'}, Sharpe {r.sharpe}, "
                     f"fitness {r.fitness}")
    return lines[-limit:]


def _names(node, out: set) -> set:
    if isinstance(node, Name):
        out.add(node.name)
    elif isinstance(node, Call):
        for a in node.args:
            _names(a, out)
        for _, v in node.kwargs:
            _names(v, out)
    elif isinstance(node, Unary):
        _names(node.operand, out)
    elif isinstance(node, Binary):
        _names(node.left, out)
        _names(node.right, out)
    elif isinstance(node, Assign):
        _names(node.value, out)
    return out


def expression_fields(expression: str, spec: FastExprSpec) -> set[str]:
    """Datafields an expression reads (variables, groups and constants left out)."""
    stmts = parse(expression)
    variables = {s.name for s in stmts if isinstance(s, Assign)}
    used: set = set()
    for s in stmts:
        _names(s, used)
    return used - variables - set(spec.groups) - set(spec.constants)


_DATE_WORDS = ("date", "period", "time of day", "currency", "identifier")


def partner_fields(meta: Mapping[str, dict], own_datasets: Collection[str], spec: FastExprSpec,
                   *, crowded: Collection[str] = (), exclude_categories: Collection[str] = (),
                   min_coverage: float | None = 0.5, min_alphas: int = 5, per_dataset: int = 8,
                   max_fields: int = 48, topics: str = "", role=None,
                   prefer_low_usage: bool = False,
                   value_share: float = 0.0) -> list[tuple[str, dict]]:
    """Fields a blend partner may use: from another dataset than the alpha's, not in an
    excluded category (price/volume, the alpha's own kind of information; risk-model
    factor loadings, which production alphas and neutralizations already carry), not
    crowded, not an id/time field (``role(field) != 'signal'``, or a description naming a
    date, period, currency or identifier), with at least ``min_alphas`` BRAIN alphas and
    coverage at least ``min_coverage`` when known. Ordered by how well the field id and
    description match ``topics`` (kinds of signal that make good partners; the Generator's
    IDF word match, ``generator._rank_datafields``), at most ``per_dataset`` per dataset.
    With ``prefer_low_usage`` the fields used by at most the median number of BRAIN alphas
    (among the eligible ones) come first, topic order kept within each half: production
    alphas are built on the much-used fields (CHN 2026-11-24: a revision-breadth partner on
    items with 5-19 alphas got under the limit, ARM scores with 146 did not).
    ``value_share`` of ``max_fields`` is kept for the least crowded datasets
    (``generator.dataset_appeal``: BRAIN value score high, few BRAIN alphas on the dataset;
    BRAIN's tip for production correlation, 2026-11-25), listed after the topic order's
    fields. A share, not a reorder: value scores are coarse (1-2 for most EUR datasets) and
    ordering by them alone dropped analyst69, the partner of the EUR accept (PROD 0.645)."""
    from .generator import _rank_datafields, dataset_appeal, dataset_facts
    own, crowded, excluded = set(own_datasets), set(crowded), set(exclude_categories)
    eligible = []
    for f, m in (meta or {}).items():
        m = m or {}
        ds, cov = m.get("dataset"), m.get("coverage")
        desc = (m.get("description") or "").lower()
        if (not ds or ds in own or m.get("category") in excluded or f in crowded
                or f in spec.base_fields or m.get("type") not in ("MATRIX", "VECTOR")
                or (m.get("alpha_count") or 0) < min_alphas
                or any(w in desc for w in _DATE_WORDS)
                or (role is not None and role(f) != "signal")
                or (min_coverage is not None and isinstance(cov, (int, float))
                    and cov < min_coverage)):
            continue
        eligible.append(f)
    ranked = _rank_datafields(eligible, topics, len(eligible), meta)
    if prefer_low_usage and ranked:
        counts = sorted(meta[f].get("alpha_count") or 0 for f in ranked)
        median = counts[(len(counts) - 1) // 2]
        ranked = sorted(ranked, key=lambda f: (meta[f].get("alpha_count") or 0) > median)
    reserve = min(max_fields, round(max_fields * max(0.0, value_share)))
    out, per = [], {}

    def take(order, limit):
        for f in order:
            if len(out) >= limit:
                break
            ds = meta[f].get("dataset")
            if per.get(ds, 0) < per_dataset and (f, meta[f]) not in out:
                per[ds] = per.get(ds, 0) + 1
                out.append((f, meta[f]))

    take(ranked, max_fields - reserve)
    if reserve:
        facts = dataset_facts(meta)
        take(sorted(ranked, key=lambda f: dataset_appeal(facts.get(meta[f].get("dataset")))),
             max_fields)
    take(ranked, max_fields)   # fewer value fields than reserved: topic order fills the rest
    return out


def blend_weight(step: Mapping, result) -> float:
    """The partner's weight in a blend: the first ``weight_by_prod`` entry
    ``[max_prod_correlation, weight]`` whose bound is at least the parent's PROD_CORRELATION
    value; ``step.weight`` (1.0) when that value is unknown or no entry matches. Evidence
    (2026-11-15..24): parents at 0.73-0.74 passed with a 1:1 partner (EUR 0.645, IND 0.69);
    a retail-flow part at 0.93 alone stayed at 0.79 with 1:1 and passed at 2:1 (CHN 0.698)."""
    default = float(step.get("weight", 1.0))
    value = ((getattr(result, "check_values", None) or {}).get("PROD_CORRELATION") or {}).get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return default
    for bound, weight in step.get("weight_by_prod") or ():
        if value <= bound:
            return float(weight)
    return default


def _rename(node, mapping: Mapping[str, str]):
    if isinstance(node, Name):
        return Name(mapping.get(node.name, node.name))
    if isinstance(node, Call):
        return Call(node.name, tuple(_rename(a, mapping) for a in node.args),
                    tuple((k, _rename(v, mapping)) for k, v in node.kwargs))
    if isinstance(node, Unary):
        return Unary(node.op, _rename(node.operand, mapping))
    if isinstance(node, Binary):
        return Binary(node.op, _rename(node.left, mapping), _rename(node.right, mapping))
    if isinstance(node, Assign):
        return Assign(mapping.get(node.name, node.name), _rename(node.value, mapping))
    return node


def _is_rank(node) -> bool:
    if isinstance(node, Unary) and node.op == "-":
        node = node.operand
    return isinstance(node, Call) and (node.name == "rank" or node.name == "group_rank")


def build_blend(expression: str, partner: str, spec: FastExprSpec, weight: float = 1.0) -> str:
    """``expression`` blended with ``partner``: (A + weight * B) [* tilt], where A is the
    alpha's final value as a rank, B the partner ranked the same way (group_rank within the
    alpha's group, else rank) with 0.5 where it has no value, and tilt a factor of the
    alpha's final product built only from base fields (a size or liquidity tilt)."""
    for op in ("rank", "if_else", "is_nan"):
        _need_op(spec, op)
    stmts, pstmts = parse(expression), parse(partner)
    head, final = stmts[:-1], stmts[-1]
    taken = {s.name for s in stmts if isinstance(s, Assign)}
    inner, tilt = final, None
    if isinstance(final, Binary) and final.op == "*":
        right = _names(final.right, set())
        if right and right <= set(spec.base_fields) and _tilted_by(final.right, next(iter(right))):
            inner, tilt = final.left, final.right
    group = None
    core = inner.operand if isinstance(inner, Unary) else inner
    if isinstance(core, Call) and core.name == "group_rank" and len(core.args) == 2 \
            and isinstance(core.args[1], Name) and core.args[1].name in spec.groups:
        group = core.args[1]
    a = inner if _is_rank(inner) else Call("rank", (inner,), ())

    def fresh(base: str) -> str:
        name, i = base, 2
        while name in taken or name in spec.reserved_names:
            name, i = f"{base}{i}", i + 1
        taken.add(name)
        return name

    pvars = [s.name for s in pstmts if isinstance(s, Assign)]
    mapping = {v: fresh(f"partner_{v}") for v in pvars}
    pstmts = tuple(_rename(s, mapping) for s in pstmts)
    pfinal = pstmts[-1]
    if group is not None:
        _need_op(spec, "group_rank")
        ranked = Call("group_rank", (pfinal, group), ())
    else:
        ranked = Call("rank", (pfinal,), ())
    va, vb, vf = fresh("blend_a"), fresh("blend_b"), fresh("blend_bf")
    filled = Call("if_else", (Call("is_nan", (Name(vb),), ()), Num("0.5"), Name(vb)), ())
    part = Name(vf) if weight == 1 else Binary("*", _num(float(weight)), Name(vf))
    out = Binary("+", Name(va), part)
    if tilt is not None:
        out = Binary("*", out, tilt)
    return render(head + pstmts[:-1] + (Assign(va, a), Assign(vb, ranked), Assign(vf, filled),
                                        out))


# ---------------------------------------------------------------------------
# the agent
# ---------------------------------------------------------------------------

def _metrics(result: ResultRecord | None) -> dict:
    if result is None:
        return {}
    keys = ("sharpe", "fitness", "turnover", "returns", "max_drawdown", "margin_bps",
            "sub_universe_sharpe", "sub_universe_cutoff", "weight_concentration",
            "self_correlation")
    out = {k: getattr(result, k) for k in keys if getattr(result, k) is not None}
    # BRAIN's own check values (LOW_2Y_SHARPE, IS_LADDER_SHARPE, ...) and the same stats with
    # BRAIN's risk factors neutralized: evidence for or against a factor neutralization
    failed = {k for k, ok in result.checks.items() if ok is False}
    checks = {k: v for k, v in result.check_values.items() if k in failed}
    if checks:
        out["failed_brain_checks"] = checks
    for name, stats in result.alt_stats.items():
        kept = {k: v for k, v in stats.items() if v is not None}
        if kept:
            out[name] = kept
    return out


class RepairAgent:
    def __init__(self, playbook: Playbook, spec: FastExprSpec, memory: MemoryStore, *,
                 llm: LLMClient | None = None, datafields: Collection[str] | None = None,
                 markets: Mapping[tuple, Mapping] | None = None,
                 limits: ComplexityLimits | None = None, max_output: int = 2048,
                 context: str = "", learning: RepairLearningConfig | None = None,
                 seed: int | None = None, field_meta: Mapping | None = None,
                 crowding: tuple[float | None, int | None] = (None, None),
                 generator_config=None, lessons: list[dict] | None = None):
        self.playbook = playbook
        # config.repair.flip_short_restricted (owner 2026-11-27): flip_sign in CHN too
        self.flip_restricted = False
        self.lessons = lessons or []   # the Lesson Writer's latest (MemoryStore.latest_lessons)
        # {(region, delay) or None: catalog meta} (load_datafield_meta; None = markets
        # without their own): datasets, categories and crowding for blend_other_dataset
        self.field_meta = field_meta or {}
        self.crowding = crowding     # generator.yaml crowding: (percentile, min_alphas)
        self.generator_config = generator_config   # field roles (id/time fields left out)
        self.context = context  # prompts.brain_context(config)
        self.spec = spec
        self.memory = memory
        # every child id handed out by this agent: a child waits in the run's queue until it
        # goes to BRAIN and is only then stored, so memory alone cannot tell its id is taken
        # (run rs20261201142615 crashed on two '_r1a' children of one root)
        self.issued: set[str] = set()
        self.llm = llm
        self.datafields = catalog(datafields)  # {id: type}: types check vec_* use
        self.markets = markets  # {(region, delay): typed catalog}, ahead of datafields
        self.limits = limits
        self.max_output = max_output
        self.learning = learning or RepairLearningConfig()
        self.rng = random.Random(seed)
        # Blend Planner (blend_planner.py): set by the research loop; None = off. pool_pnl:
        # {region: {alpha id: daily PnL}} of our submitted pool alphas
        self.blend = None
        self.pool_pnl: dict[str, dict] = {}
        # revision-breadth blends by rule (breadth.py): a BreadthConfig, None = off
        self.breadth = None
        # economic review of rule-built blends (blend_check.py): config and reviewer model,
        # set by the research loop; None = no review (tests, cli repair)
        self.blend_check = None
        self.blend_checker = None
        # the track the research run repairs (None = regular, "power_pool" in a theme run):
        # a regular run learns its lever order from regular repairs only
        self.track: str | None = None

    def evidence(self) -> tuple[list, LeverStats, list]:
        """Repair events, lever statistics and the outcome rows, read fresh from memory."""
        outcomes = self.memory.candidate_outcomes()
        # Power Pool repairs are judged on another bar: they never steer a regular run's
        # lever order (a theme run learns from both: few Power Pool repairs exist)
        learn_from = outcomes if self.track == POWER_POOL else power_pool.regular_outcomes(outcomes)
        events = repair_events(learn_from, self.learning)
        return events, LeverStats.from_events(events, self.learning.prior,
                                              self.learning.region_prior_strength), outcomes

    def ranked(self, candidate: CandidateRecord, decision: DecisionRecord,
               result: ResultRecord | None, stats: LeverStats) -> list[tuple[Lever, float]]:
        failing = failing_classes(decision, result) | {decision.failure_class}
        ranked = rank_levers(self.playbook, decision.failure_class, failing, stats,
                             self.learning, self.rng, region=candidate.region,
                             need=needs(decision, result, failing))
        if any(r.startswith(FACTOR_FIRST) for r in decision.reasons):
            # BRAIN's risk-neutralized Sharpe is far better than the raw one: remove the
            # factors first, and never flip the sign of a signal that only needs them gone
            factor = [x for x in ranked if x[0].name.startswith("neutralize_")]
            # BRAIN's risk-neutralized ("risk-handled") stats are the alpha under
            # SLOW_AND_FAST (BRAIN's simulation-limit guide): that lever's result is already
            # shown, so it goes first; the others are its variants (and STATISTICAL apart)
            factor.sort(key=lambda x: x[0].name != RISK_HANDLED_LEVER)
            rest = [x for x in ranked
                    if not x[0].name.startswith("neutralize_") and x[0].name != "flip_sign"]
            ranked = factor + rest
        elif any(r.startswith(SIGN_FIRST) for r in decision.reasons):
            # flip alone: every other fix on the unflipped alpha keeps its negative sign
            # (wasted simulations); the next wave starts from the flipped child's real
            # numbers. A sign-first alpha is measured as if flipped, so it gets a big wave.
            # Only the flip, even when this class has none: once the flip was tried the
            # lineage goes on from the flipped child, never from the negative parent
            ranked = [x for x in ranked if x[0].name == "flip_sign"]
        return ranked

    def repair(self, candidate: CandidateRecord, decision: DecisionRecord,
               result: ResultRecord | None = None,
               pool_expressions: list[str] | None = None) -> RepairOutcome:
        out = RepairOutcome(candidate.candidate_id)
        if not self.playbook.entries.get(decision.failure_class):
            out.notes.append(f"no playbook entry for {decision.failure_class!r}")
            return out
        events, stats, outcomes = self.evidence()
        left, why = family_budget(candidate, outcomes, self.learning)
        if left <= 0:
            out.notes.append(f"no repair: {why}")
            return out
        ranked = self.ranked(candidate, decision, result, stats)
        keep = {lv.name for _, lv in self._feasible(
            [(decision, lv) for lv, _ in ranked], candidate, decision, result, out)}
        ranked = [x for x in ranked if x[0].name in keep]
        out.notes.append("lever order: " + ", ".join(f"{lv.name} {sc:g}" for lv, sc in ranked))
        tried = set(self.memory.lineage_levers(candidate.candidate_id)) - self._repeatable()
        self._outcomes = outcomes
        for lever, _ in ranked:
            if lever.name in tried:
                continue
            child = self._try(candidate, lever, decision, result, pool_expressions, events, out)
            if child is not None:
                out.child, out.lever = child, lever.name
                out.notes.append(f"{lever.name}: applied")
                return out
        out.notes.append("repair exhausted: every lever for this failure class was tried or "
                         "did not apply")
        return out

    def repair_wave(self, candidate: CandidateRecord, decision: DecisionRecord,
                    result: ResultRecord | None = None,
                    pool_expressions: list[str] | None = None, *,
                    size: int | None = None,
                    priority: Collection[str] = ()) -> RepairOutcome:
        """Up to ``size`` (``fixes_per_wave``) children of different levers, to simulate
        together. Levers come from every class the alpha fails (primary first), skipping
        levers along its lineage and levers already tried on this same parent (an earlier
        wave); ``priority`` levers (ones that helped a sibling) go first, then one lever of
        each kind (LEVER_KINDS) in rank order before a second of any kind. At most
        ``model_levers_per_wave`` model levers are tried, since model calls are the scarce
        budget. The lineage's repair budget caps the wave."""
        out = RepairOutcome(candidate.candidate_id)
        if not self.playbook.entries.get(decision.failure_class):
            out.notes.append(f"no playbook entry for {decision.failure_class!r}")
            return out
        events, stats, outcomes = self.evidence()
        left, why = family_budget(candidate, outcomes, self.learning)
        if left <= 0:
            out.notes.append(f"no repair: {why}")
            return out
        mech_only = False
        if size is None:
            size, why = wave_size(decision, result, self.learning, self.playbook)
            out.notes.append(f"wave size {size}: {why}")
            mech_only = mechanical_only(decision, result, self.learning)
        size = min(size, left)
        if size <= 0:
            out.notes.append("no repair: wave size 0")
            return out
        tried = set(self.memory.lineage_levers(candidate.candidate_id))
        tried |= {r["candidate"].lever for r in outcomes
                  if r["candidate"].parent_id == candidate.candidate_id and r["candidate"].lever}
        tried -= self._repeatable()
        self._outcomes = outcomes
        options = self._wave_options(candidate, decision, result, stats, tried, priority)
        options = self._feasible(options, candidate, decision, result, out)
        # an alpha whose lineage starts from a field scan has no hypothesis: no blends (a
        # signal with no economic reason is not blended; owner 2026-12-01)
        # a Power Pool alpha is one idea in at most 3 fields: no blends either (owner
        # 2026-12-02); the shape check would drop most, after their model calls
        pp = candidate.track == POWER_POOL
        no_story = self._scan_lineage(candidate, outcomes) or pp
        if no_story:
            dropped = [lv.name for _, lv in options
                       if lv.name in feasibility.BLEND_LEVERS]
            options = [x for x in options if x[1].name not in feasibility.BLEND_LEVERS]
            out.notes.append(("Power Pool alpha (one idea, at most 3 fields)" if pp else
                              "field-scan lineage (no hypothesis)") + ": no blends"
                             + (f" ({', '.join(dropped)} left out)" if dropped else ""))
        # owner 2026-11-25: an alpha failing production correlation always gets a model call;
        # that class's model levers take the wave's model slot first
        # (an alpha in a mechanical-only tier gets no model call, production correlation
        # included: owner 2026-11-25)
        prod = PROD_CLASS in (failing_classes(decision, result) | {decision.failure_class}) \
            and bool(self.playbook.entries.get(PROD_CLASS)) and not mech_only
        if prod:
            names = {lv.name for lv in self.playbook.entries[PROD_CLASS]}
            first = [x for x in options if x[1].name in names and not _mechanical(x[1].name)]
            options = first + [x for x in options if x not in first]
            if self.llm is None:
                out.notes.append("production correlation needs a model call; no model is "
                                 "configured")
        parts = self._parts(self._part_base(candidate, outcomes), outcomes)
        parts_first: list = []
        if sum(r["result"] is not None for r in parts) >= 1:
            # parts were measured alone (owner 2026-11-27): dropping the weak part
            # (mechanical) and the model's rewrite of the combination (reweight_legs) go
            # before every other fix, breadth and planned blends included; in run
            # rs20261127085437 the EUR lead's parts were measured (one at sub-universe ratio
            # 0.19) and its next wave was two more breadth blends
            parts_first = [x for x in options if x[1].name == DROP_LEVER] + (
                [x for x in options if x[1].name == REWEIGHT_LEVER] if not prod else [])
            options = parts_first + [x for x in options if x not in parts_first]
        out.notes.append("wave order: " + ", ".join(lv.name for _, lv in options))
        seen = {(candidate.expression, candidate.universe, candidate.decay,
                 candidate.neutralization, candidate.truncation)}
        model_tries = 0

        def take(d, lever) -> None:
            nonlocal model_tries
            if not _mechanical(lever.name):
                if (mech_only or self.llm is None
                        or model_tries >= self.learning.model_levers_per_wave):
                    return
            calls = out.llm_calls
            child = self._try(candidate, lever, d, result, pool_expressions, events, out)
            if out.llm_calls > calls:   # the slot is spent only when the model was asked
                model_tries += 1
            if child is None:
                return
            key = (child.expression, child.universe, child.decay, child.neutralization,
                   child.truncation)
            if key in seen:
                out.notes.append(f"{lever.name}: same experiment as another fix in this wave")
                return
            seen.add(key)
            if self.memory.has_result_for_hash(experiment_hash(child)):
                out.notes.append(f"{lever.name}: skipped (this experiment is already in memory)")
                return
            if (unfit := self._shape_problems(child)):   # the next lever gets the slot
                out.notes.append(f"{lever.name}: breaks the Power Pool shape ({'; '.join(unfit)})")
                return
            out.children.append(dataclasses.replace(
                child, candidate_id=self._free_id(child.candidate_id, out.children)))
            out.notes.append(f"{lever.name}: applied")

        for d, lever in parts_first:
            if len(out.children) >= size:
                break
            take(d, lever)
        options = [x for x in options if x not in parts_first]
        failing_all = failing_classes(decision, result) | {decision.failure_class}
        sign_first = any(r.startswith(SIGN_FIRST) for r in decision.reasons)
        if not sign_first:
            for child in self._combined(candidate, outcomes, size - len(out.children), out):
                key = (child.expression, child.universe, child.decay, child.neutralization,
                       child.truncation)
                if key in seen or self.memory.has_result_for_hash(experiment_hash(child)):
                    out.notes.append(f"{COMBINE_LEVER}: same experiment as another fix or "
                                     f"one in memory")
                    continue
                seen.add(key)
                out.children.append(dataclasses.replace(
                    child, candidate_id=self._free_id(child.candidate_id, out.children)))

        def info_blocked(name: str) -> str | None:
            return feasibility.blocked(name, mechanical=False, decision=decision,
                                       result=result, failing=failing_all,
                                       sign_first=sign_first,
                                       config=self.learning.feasibility)
        # owner 2026-11-27: a close lead failing an information class first gets blends
        # with analyst net revision breadth, built by rule (breadth.py, no model call)
        if self.breadth is not None and no_story:
            pass
        elif self.breadth is not None and (why := info_blocked(breadth.BREADTH_LEVER)):
            out.notes.append(f"breadth blend: not feasible: {why}")
        elif self.breadth is not None and len(out.children) < size:
            for child in self._breadth_blends(candidate, decision, result, outcomes,
                                              size - len(out.children), out):
                key = (child.expression, child.universe, child.decay,
                       child.neutralization, child.truncation)
                if key in seen or self.memory.has_result_for_hash(experiment_hash(child)):
                    out.notes.append(f"{child.lever}: same experiment as another fix or "
                                     f"one in memory")
                    continue
                seen.add(key)
                out.children.append(dataclasses.replace(
                    child, candidate_id=self._free_id(child.candidate_id, out.children)))
        # owner 2026-11-26: a close lead failing an information class gets a model-planned
        # wave of blends (blend_planner.py); the rest of the wave is mechanical
        if self.blend is not None and not mech_only and not no_story \
                and len(out.children) < size:
            ok, why = blend_planner.eligible(decision, result, failing_all, self.blend.config)
            if ok and (bad := info_blocked(blend_planner.BLEND_PLAN)):
                ok, why = False, f"not feasible: {bad}"
            out.notes.append(f"blend plan: {why}")
            if ok and self.llm is not None:
                calls = out.llm_calls
                for child in self._planned_blends(candidate, decision, result, failing_all,
                                                  outcomes, size - len(out.children), out):
                    key = (child.expression, child.universe, child.decay,
                           child.neutralization, child.truncation)
                    if key in seen or self.memory.has_result_for_hash(experiment_hash(child)):
                        out.notes.append(f"{child.lever}: same experiment as another fix or "
                                         f"one in memory")
                        continue
                    seen.add(key)
                    out.children.append(dataclasses.replace(
                        child, candidate_id=self._free_id(child.candidate_id, out.children)))
                if out.llm_calls > calls:   # the planning call is the wave's model call
                    model_tries = self.learning.model_levers_per_wave
                    prod = False
                    options = [x for x in options if x[1].name != BLEND_LEVER]
        for d, lever in options:
            if len(out.children) >= size:
                break
            take(d, lever)
        if prod and model_tries == 0:
            out.notes.append("no model call for production correlation: its model levers "
                             "did not apply (see the notes above)")
        # part and partner tests only alongside fixes: with no feasible fix the alpha is
        # not worth the extra simulations (run rs20261127085437: two part tests of a JPN
        # alpha at Sharpe 1.10 whose fixes were all mechanical)
        # sub-universe alone fails with Sharpe to spare (feasibility.sub_room): the parts of
        # the blend's base are tested alone too, so the next wave can drop or tilt the
        # small-cap part (drop_weak_legs reads them)
        sub_mode = self.learning.feasibility.enabled and feasibility.sub_room(
            result, failing_all, feasibility.sharpe_bar(decision, result),
            self.learning.feasibility)
        if sub_mode:
            out.notes.append("sub-universe only, Sharpe to spare: no blends; tilt a part and "
                             "test the base's parts")
        if (out.children or sub_mode) and not sign_first:
            room = left - len(out.children)
            tests = self._leg_tests(candidate, outcomes, room, out,
                                    source=self._part_base(candidate, outcomes)
                                    if sub_mode else None)
            if not pp:   # a partner test only serves a blend, which a Power Pool alpha never gets
                tests += self._partner_test(candidate, result, outcomes, out)
            for child in tests[:max(room, 0)]:
                key = (child.expression, child.universe, child.decay, child.neutralization,
                       child.truncation)
                if key in seen or self.memory.has_result_for_hash(experiment_hash(child)):
                    continue
                seen.add(key)
                out.children.append(dataclasses.replace(
                    child, candidate_id=self._free_id(child.candidate_id, out.children)))
        self._check_blends(candidate, out)
        self._fit_power_pool(out)
        if out.children:
            out.child, out.lever = out.children[0], out.children[0].lever
        else:
            out.notes.append("repair exhausted: every lever for the failing classes was "
                             "tried or did not apply")
        return out

    def _scan_lineage(self, c: CandidateRecord, outcomes: list[dict]) -> bool:
        """``c`` or an ancestor is a field scan (signal_search.py): no hypothesis."""
        from .signal_search import SCAN_LEVER
        by_id = {o["candidate"].candidate_id: o["candidate"] for o in outcomes}
        node, seen = c, set()
        while node is not None and node.candidate_id not in seen:
            if node.lever == SCAN_LEVER:
                return True
            seen.add(node.candidate_id)
            node = by_id.get(node.parent_id) if node.parent_id else None
        return False

    def _check_blends(self, candidate: CandidateRecord, out: RepairOutcome) -> None:
        """Economic review of the wave's rule-built blends (blend_check.py): blends the
        reviewer does not keep are dropped, kept ones carry its mechanism."""
        cfg = self.blend_check
        if cfg is None or not cfg.enabled:
            return
        blends = [c for c in out.children if c.lever in cfg.levers]
        if not blends:
            return
        res = blend_check.review(self.blend_checker, candidate, blends,
                                 self._meta(candidate.region, candidate.delay), self.spec, cfg,
                                 context=self.context, max_output=self.max_output)
        out.llm_calls += res.llm_calls
        out.notes += res.notes
        kept = {c.candidate_id: c for c in res.kept}
        out.children = [kept.get(c.candidate_id, c) for c in out.children
                        if c.lever not in cfg.levers or c.candidate_id in kept]

    def root_wave(self, candidate: CandidateRecord, decision: DecisionRecord,
                  result: ResultRecord | None, kind: str, *, grid_levers: Collection[str] = (),
                  size: int = 3) -> RepairOutcome:
        """A wave for a root that got no repair wave (signal_search.py, owner 2026-12-01), no
        model call. ``kind`` 'strong': a negative root where flips mirror gets its flip
        alone; else breadth blends, an accepted blend's partner (recipe_blend), then
        ``grid_levers`` while room is left. 'grid': ``grid_levers`` (factor
        neutralizations). The lineage budget applies; a root that already has children
        gets none."""
        out = RepairOutcome(candidate.candidate_id)
        events, stats, outcomes = self.evidence()
        if any(o["candidate"].parent_id == candidate.candidate_id for o in outcomes):
            out.notes.append("no root wave: this alpha already has children")
            return out
        left, why = family_budget(candidate, outcomes, self.learning)
        size = min(size, left)
        if size <= 0:
            out.notes.append(f"no root wave: {why if left <= 0 else 'size 0'}")
            return out
        self._outcomes = outcomes
        out.notes.append(f"root wave ({kind}), size {size}")
        seen = {(candidate.expression, candidate.universe, candidate.decay,
                 candidate.neutralization, candidate.truncation)}

        def add(child: CandidateRecord | None) -> None:
            if child is None or len(out.children) >= size:
                return
            key = (child.expression, child.universe, child.decay, child.neutralization,
                   child.truncation)
            if key in seen or self.memory.has_result_for_hash(experiment_hash(child)):
                out.notes.append(f"{child.lever}: same experiment as another fix or one in "
                                 f"memory")
                return
            seen.add(key)
            out.children.append(dataclasses.replace(
                child, candidate_id=self._free_id(child.candidate_id, out.children)))
            out.notes.append(f"{child.lever}: applied")

        def lever(name: str) -> Lever:
            return Lever(name, self.playbook.step_for(name) or {})

        sharpe = result.sharpe if result is not None else None
        if kind == "strong" and isinstance(sharpe, (int, float)) and sharpe < 0:
            add(self._try(candidate, lever("flip_sign"), decision, result, (), events, out))
            if not out.children:
                out.notes.append("root wave: the flip did not apply")
            return self._done(out)
        if kind == "strong" and candidate.track == POWER_POOL:
            out.notes.append("Power Pool root: no blends, grid levers only")
        elif kind == "strong":
            if self.breadth is not None:
                for child in self._breadth_blends(candidate, decision, result, outcomes,
                                                  size, out, force=True):
                    add(child)
            if len(out.children) < size:
                try:
                    rep = self._recipe_blend(candidate, lever(RECIPE_LEVER).step, result, out)
                    add(self._child(candidate, rep, RECIPE_LEVER))
                except LeverNotApplicable as exc:
                    out.notes.append(f"{RECIPE_LEVER}: not applicable ({exc})")
        for name in grid_levers:
            if len(out.children) >= size:
                break
            add(self._try(candidate, lever(name), decision, result, (), events, out))
        self._check_blends(candidate, out)
        self._fit_power_pool(out)
        return self._done(out)

    def _shape_problems(self, c: CandidateRecord) -> list[str]:
        """BRAIN's Power Pool shape for a Power Pool child (power_pool.shape_problems);
        [] for a regular one."""
        if c.track != POWER_POOL:
            return []
        return power_pool.shape_problems(
            c, self.spec, catalog_for(self.markets, self.datafields, c.region, c.delay))

    def _fit_power_pool(self, out: RepairOutcome) -> None:
        """Drop Power Pool children that break the shape (blends, breadth, combined fixes
        that the per-lever check in a wave does not see)."""
        keep = []
        for c in out.children:
            unfit = self._shape_problems(c)
            if unfit:
                out.notes.append(f"{c.lever}: breaks the Power Pool shape ({'; '.join(unfit)}), "
                                 "not simulated")
            else:
                keep.append(c)
        out.children[:] = keep

    @staticmethod
    def _done(out: RepairOutcome) -> RepairOutcome:
        if out.children:
            out.child, out.lever = out.children[0], out.children[0].lever
        else:
            out.notes.append("root wave: no fix applied")
        return out

    def _combined(self, candidate: CandidateRecord, outcomes: list[dict], room: int,
                  out: RepairOutcome) -> list[CandidateRecord]:
        """Children that add an improving sibling's change to ``candidate`` (method: combine
        fixes). Only when ``candidate`` itself got closer to accept than its parent and a
        sibling (same parent) did too, and the two changes touch different things: one
        changed only settings (neutralization, decay, truncation, universe), the other the
        expression. IND 2026-11-30: from lead r02a92_001_c1_r2b, STATISTICAL alone took
        robust-universe 0.77 -> 0.92 and breadth at weight 2 alone 0.77 -> 0.96; both
        together 1.06 (Sharpe 2.66), passing. A breadth child's priority lever reached the
        STATISTICAL child only one way round: breadth is not a playbook lever, and a breadth
        tag tried by a sibling is never offered again."""
        if room <= 0 or not candidate.parent_id:
            return []
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        parent, own = by_id.get(candidate.parent_id), by_id.get(candidate.candidate_id)
        if parent is None or own is None:
            return []
        pen = self.learning.unmeasured_failure_penalty
        pdist = distance(parent["decision"], parent["result"], pen)
        cdist = distance(own["decision"], own["result"], pen)
        if pdist is None or cdist is None or cdist >= pdist:
            return []
        p = parent["candidate"]
        mine = _settings_change(p, candidate)
        mine_expr = _expr_changed(p, candidate)
        closer = []
        for o in outcomes:
            s = o["candidate"]
            if s.parent_id != p.candidate_id or s.candidate_id == candidate.candidate_id \
                    or o["decision"] is None or o["decision"].decision not in ("repair",
                                                                              "pending"):
                continue
            dist = distance(o["decision"], o["result"], pen)
            if dist is not None and dist < pdist:
                closer.append((dist, s.candidate_id, s))
        kids = []
        for _, _, s in sorted(closer):
            if len(kids) >= room:
                break
            theirs, their_expr = _settings_change(p, s), _expr_changed(p, s)
            if theirs and not their_expr:          # their settings onto our alpha (theirs
                new = dataclasses.replace(candidate, **theirs)   # win: it is their change)
            elif their_expr and not mine_expr and mine:   # our settings onto their alpha
                new = dataclasses.replace(candidate, expression=s.expression,
                                          **{k: v for k, v in theirs.items() if k not in mine})
            else:
                continue
            if (not _settings_change(candidate, new) and not _expr_changed(candidate, new)) \
                    or (not _settings_change(s, new) and not _expr_changed(s, new)):
                continue                           # nothing new: our alpha or the sibling
            child = self._child(candidate, new, COMBINE_LEVER)
            if child is None:
                out.notes.append(f"{COMBINE_LEVER}: with {s.candidate_id} gave an invalid "
                                 f"candidate")
                continue
            child = dataclasses.replace(child, hypothesis=(
                f"{candidate.hypothesis} [combine: + the change of {s.candidate_id} "
                f"({s.lever}), which also got closer to accept]"))
            kids.append(child)
            out.notes.append(f"{COMBINE_LEVER}: + {s.lever} of {s.candidate_id}")
        return kids

    def _pooled_fields(self, region: str, by_id: Mapping[str, dict]) -> set[str]:
        """Fields read by the active pool alphas (submitted ones, under ``pool_admits:
        submitted``) of ``region``."""
        out: set[str] = set()
        for i in Pool(self.memory).alpha_ids():
            o = by_id.get(i)
            if o is None or o["candidate"].region != region:
                continue
            try:
                out |= set(analyze(o["candidate"].expression, self.spec).fields_used)
            except FastExprError:
                continue
        return out

    def _breadth_blends(self, c: CandidateRecord, decision: DecisionRecord,
                        result: ResultRecord | None, outcomes: list[dict], room: int,
                        out: RepairOutcome, *, force: bool = False) -> list[CandidateRecord]:
        """Blends with analyst net revision breadth (breadth.py), built on the lineage's last
        non-blend alpha: at most ``variants_per_wave`` and ``max_per_lineage``. ``force``
        (a strong root, signal_search.py): no failure-class or distance condition."""
        cfg = self.breadth
        failing = failing_classes(decision, result) | {decision.failure_class}
        ok, why = ((cfg.enabled, "strong root" if cfg.enabled else "breadth blends off")
                   if force else breadth.eligible(decision, result, failing, cfg, distance))
        out.notes.append(f"breadth blend: {why}")
        if not ok or room <= 0:
            return []
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        root = blend_planner.lineage_root(c, by_id)
        lineage = [o["candidate"] for o in outcomes
                   if o["candidate"].candidate_id.startswith(root)]
        done = sum(1 for k in lineage if k.lever == breadth.BREADTH_LEVER)
        left = min(room, cfg.variants_per_wave, cfg.max_per_lineage - done)
        if left <= 0:
            out.notes.append(f"breadth blend: {done} already in this lineage "
                             f"(max_per_lineage {cfg.max_per_lineage})")
            return []
        meta = self._meta(c.region, c.delay)
        fams = breadth.families(meta, cfg, skip=set(self.spec.base_fields) | set(self.spec.groups))
        base = blend_planner.blend_base(c, by_id)
        try:
            used = set(analyze(base.expression, self.spec).fields_used)
        except FastExprError:
            used = set()
        # left out: the alpha's own datasets, and a dataset whose revision families (up and
        # down fields) it already reads. A part that reads another field of a revision
        # dataset (AMR lead 2026-11-28: model39 + the analyst69 EPS level) does not hold
        # its breadth, so that dataset's breadth stays a partner.
        own = {base.dataset, c.dataset} | {
            ds for ds, fs in fams.items()
            if any(f.up in used or f.down in used for f in fs)}
        accepted = [o["candidate"].expression for o in outcomes
                    if o["decision"] is not None and o["decision"].decision == "accept"]
        plan = breadth.variants(fams, own, cfg, proven=breadth.accepted_datasets(fams, accepted),
                                tried=breadth.tried_tags(k.hypothesis for k in lineage),
                                pooled=self._pooled_fields(c.region, by_id))
        if not plan:
            out.notes.append("breadth blend: no revision families in another dataset of "
                             "this market")
            return []
        kids = []
        proven = breadth.accepted_datasets(fams, accepted)
        min_sharpe = self.blend.config.min_partner_sharpe if self.blend is not None else 0.5
        checked: dict[str, str] = {}
        for ds, items, w in plan:
            if len(kids) >= left:
                break
            partner = breadth.partner_expression(items, cfg)
            if ds not in checked:
                checked[ds] = self._breadth_proof(ds, c, result, outcomes, meta, proven,
                                                  min_sharpe, out)
            if checked[ds] == "skip":
                continue
            if checked[ds] == "test":
                # never measured in this market (owner 2026-11-27): one partner-alone test
                # instead of blends; JPN analyst44 breadth was blended twice (Sharpe 1.44,
                # 0.92 from 2.0) before a partner-alone test gave 0.09
                checked[ds] = "skip"
                new = dataclasses.replace(
                    c, expression=_rank_text(partner, self.spec), dataset=ds,
                    hypothesis=f"Partner-alone test of {ds} net revision breadth "
                               f"({', '.join(f.item for f in items)}) in {c.region}, before "
                               f"blending it into {c.candidate_id}.")
                child = self._child(c, new, blend_planner.PARTNER_ALONE)
                if child is not None:
                    out.notes.append(f"breadth blend: {ds} never measured alone in "
                                     f"{c.region}; partner-alone test first")
                    kids.append(child)
                continue
            try:
                expr = build_blend(base.expression, partner, self.spec, weight=w)
            except (FastExprError, LeverNotApplicable) as exc:
                out.notes.append(f"breadth blend: cannot build with {ds}: {exc}")
                continue
            new = dataclasses.replace(
                c, expression=expr,
                hypothesis=f"{breadth.tag(ds, items, w)} {base.hypothesis or ''} Blended with "
                           f"{ds} net revision breadth (up minus down estimate revisions over "
                           f"the estimate count) on {', '.join(f.item for f in items)}: news "
                           f"analysts are acting on that production alphas built on the "
                           f"alpha's own data do not hold.".strip())
            child = self._child(c, new, breadth.BREADTH_LEVER)
            if child is None:
                out.notes.append(f"breadth blend with {ds} failed validation")
                continue
            out.notes.append(f"{breadth.BREADTH_LEVER}: {ds} x{w:g} on "
                             f"{', '.join(f.item for f in items)}")
            kids.append(child)
        return kids

    def _planned_blends(self, c: CandidateRecord, decision: DecisionRecord,
                        result: ResultRecord | None, failing: set[str], outcomes: list[dict],
                        size: int, out: RepairOutcome) -> list[CandidateRecord]:
        """Children of a planned blend wave (blend_planner.py): blends on the lineage's last
        non-blend alpha and partner-alone tests, each checked by rules and reviewed."""
        cfg = self.blend.config
        meta = self.field_meta.get((c.region, c.delay), self.field_meta.get(None)) or {}
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        base = blend_planner.blend_base(c, by_id)
        bar = feasibility.sharpe_bar(decision, result) or 1.0
        cands = blend_planner.partner_candidates(
            c, result, failing, outcomes, meta, self.spec, self.generator_config,
            self.pool_pnl.get(c.region, {}), cfg, bar)
        root = blend_planner.lineage_root(c, by_id)
        tried = []
        for o in outcomes:
            k, r, d = o["candidate"], o["result"], o["decision"]
            if k.candidate_id.startswith(root) and k.lever and r is not None:
                prod = ((r.check_values or {}).get("PROD_CORRELATION") or {}).get("value")
                tried.append(f"{k.lever}: Sharpe {r.sharpe}, fitness {r.fitness}"
                             + (f", PROD {prod}" if prod is not None else "")
                             + (f" -> {d.decision}/{d.failure_class}" if d else ""))
        metrics = _metrics(result)
        if result is not None and result.yearly:
            metrics["yearly_sharpe"] = {y.year: y.sharpe for y in result.yearly}
        plan = self.blend.plan(c, decision, result, failing, cands, catalog=self._fields(c),
                               outcomes=outcomes, meta=meta, max_variants=size,
                               metrics=metrics, tried=tried[-12:],
                               lessons=self._lessons_for(c))
        out.llm_calls += plan.llm_calls
        out.notes += plan.notes
        out.notes += [f"blend plan dropped: {x}" for x in plan.dropped]
        model = getattr(self.llm, "model", c.model)
        kids = []
        for v in plan.variants:
            if v.weight is None:
                new = dataclasses.replace(
                    c, expression=v.partner, dataset=v.dataset, model=model,
                    hypothesis=f"Partner-alone test of {v.dataset} for {c.candidate_id}: "
                               f"{v.mechanism}")
                lever = blend_planner.PARTNER_ALONE
            else:
                try:
                    expr = build_blend(base.expression, v.partner, self.spec, weight=v.weight)
                except (FastExprError, LeverNotApplicable) as exc:
                    out.notes.append(f"blend plan: cannot build the blend with {v.dataset}: "
                                     f"{exc}")
                    continue
                new = dataclasses.replace(
                    c, expression=expr, model=model,
                    hypothesis=f"{blend_planner.tag(v.dataset, v.weight)} "
                               f"{base.hypothesis or ''} Blended with {v.dataset}: "
                               f"{v.mechanism}".strip())
                lever = blend_planner.BLEND_PLAN
            child = self._child(c, new, lever)
            if child is None:
                out.notes.append(f"blend plan: {lever} with {v.dataset} failed validation")
                continue
            out.notes.append(f"{lever}: {v.dataset}"
                             + (f" x{v.weight:g}" if v.weight else "") + f": {v.mechanism[:120]}")
            kids.append(child)
        return kids[:size]

    def _repeatable(self) -> set[str]:
        """Levers whose playbook step says ``repeatable: true``: they may be applied again
        along a lineage (each call writes something new, e.g. another blend partner)."""
        return {lv.name for levers in self.playbook.entries.values() for lv in levers
                if isinstance(lv.step, Mapping) and lv.step.get("repeatable")}

    def _wave_options(self, candidate, decision, result, stats, tried,
                      priority) -> list[tuple[DecisionRecord, Lever]]:
        """(decision with the lever's class as failure class, lever) in wave order."""
        failing = failing_classes(decision, result) | {decision.failure_class}
        order = [decision.failure_class] + sorted(failing - {decision.failure_class})
        ranked: list[tuple[DecisionRecord, Lever]] = []
        names: set[str] = set()
        for cls in order:
            if not self.playbook.entries.get(cls):
                continue
            d = dataclasses.replace(decision, failure_class=cls)
            for lever, _ in self.ranked(candidate, d, result, stats):
                if lever.name not in tried and lever.name not in names:
                    names.add(lever.name)
                    ranked.append((d, lever))
        first = [x for p in priority for x in ranked if x[1].name == p]
        last = [x for x in ranked if x[1].name in PINNED_LAST and x not in first]
        rest = [x for x in ranked if x not in first and x not in last]
        kinds = {lever_kind(lv.name) for _, lv in first}
        spread = []
        for x in rest:   # one lever per kind, in rank order
            k = lever_kind(x[1].name)
            if k not in kinds:
                kinds.add(k)
                spread.append(x)
        # the catch-all model_repair stays last: it costs a model call
        options = first + spread + [x for x in rest if x not in spread] + last
        if any(r.startswith(SIGN_FIRST) for r in decision.reasons):
            # sign first: the flip alone (see ``ranked``); every other fix of the unflipped
            # alpha keeps its negative sign; no flip left (already tried) = no wave here
            options = [x for x in options if x[1].name == "flip_sign"]
        return options

    def variants(self, candidate: CandidateRecord, decision: DecisionRecord,
                 result: ResultRecord | None = None, *, limit: int | None = None,
                 use_model: bool = False, ignore_budget: bool = False,
                 pool_expressions: list[str] | None = None) -> tuple[list[CandidateRecord], list[str]]:
        """One child per applicable lever, best ranked first: every lever of every class the
        alpha fails (primary class first), for rescuing an alpha by hand. Model levers are
        skipped unless ``use_model``. The lineage's repair budget caps how many children are
        returned unless ``ignore_budget``."""
        notes: list[str] = []
        events, stats, outcomes = self.evidence()
        if not ignore_budget:
            left, why = family_budget(candidate, outcomes, self.learning)
            if left <= 0:
                return [], [f"no repair: {why}"]
            limit = left if limit is None else min(limit, left)
        failing = failing_classes(decision, result) | {decision.failure_class}
        order = [decision.failure_class] + sorted(failing - {decision.failure_class})
        tried = set(self.memory.lineage_levers(candidate.candidate_id))
        children: list[CandidateRecord] = []
        seen = {(candidate.expression, candidate.universe, candidate.decay,
                 candidate.neutralization, candidate.truncation)}
        names: set[str] = set()
        for cls in order:
            if not self.playbook.entries.get(cls):
                continue
            d = dataclasses.replace(decision, failure_class=cls)
            for lever, _ in self.ranked(candidate, d, result, stats):
                if lever.name in tried or lever.name in names:
                    continue
                mechanical = _mechanical(lever.name)
                if not mechanical and not use_model:
                    notes.append(f"{lever.name}: skipped (model lever)")
                    continue
                out = RepairOutcome(candidate.candidate_id)
                child = self._try(candidate, lever, d, result, pool_expressions, events, out)
                notes += out.notes
                key = (child.expression, child.universe, child.decay, child.neutralization,
                       child.truncation) if child else None
                if child is None or key in seen:
                    continue
                seen.add(key)
                if self.memory.has_result_for_hash(experiment_hash(child)):
                    notes.append(f"{lever.name}: skipped (this experiment is already in memory)")
                    continue
                names.add(lever.name)
                children.append(dataclasses.replace(
                    child, candidate_id=self._free_id(child.candidate_id, children)))
                if limit is not None and len(children) >= limit:
                    return children, notes
        return children, notes

    def _free_id(self, base: str, taken: list[CandidateRecord]) -> str:
        """``base`` plus the first letter suffix not used in this batch, handed out earlier
        by this agent (``issued``: queued, not yet stored) or in memory."""
        used = {c.candidate_id for c in taken}
        for suffix in (a + b for a in ("", *string.ascii_lowercase)
                       for b in string.ascii_lowercase):
            cid = base + suffix
            if cid not in used and cid not in self.issued \
                    and self.memory.get_candidate(cid) is None:
                self.issued.add(cid)
                return cid
        raise RuntimeError(f"no free candidate id for {base}")

    def _try(self, candidate, lever, decision, result, pool, events, out) -> CandidateRecord | None:
        try:
            repaired = self._apply(candidate, lever, decision, result, pool, events, out)
        except LeverNotApplicable as exc:
            out.notes.append(f"{lever.name}: not applicable ({exc})")
            return None
        child = self._child(candidate, repaired, lever.name)
        if child is None:
            out.notes.append(f"{lever.name}: produced an invalid candidate")
        return child

    def _combo(self, c: CandidateRecord, lever: Lever, result, out) -> CandidateRecord:
        applied, skipped = 0, []
        for part in combo_parts(lever.name):
            fn = MECHANICAL.get(part)
            if fn is None:
                raise LeverNotApplicable(f"combination part {part!r} is not a mechanical lever")
            step = lever.step.get(part)
            step = self.playbook.step_for(part) if step is None else step
            if step is None:
                raise LeverNotApplicable(f"no step for combination part {part!r}")
            try:
                c = fn(c, step, self.spec, result)
                applied += 1
            except LeverNotApplicable as exc:
                skipped.append(f"part {part}: {exc}")
        if not applied:
            raise LeverNotApplicable("; ".join(skipped))
        out.notes += [f"{lever.name}: skipped {x}" for x in skipped]
        return c

    def _apply(self, c: CandidateRecord, lever: Lever, decision, result, pool, events, out):
        if combo_parts(lever.name):
            return self._combo(c, lever, result, out)
        fn = MECHANICAL.get(lever.name)
        if fn is not None:
            step = lever.step
            if lever.name == "flip_sign" and (self.flip_restricted or any(
                    COST_FLIP in r for r in (getattr(decision, "reasons", None) or []))):
                # a flip worth its trading costs (evaluator.flip_estimate)
                step = {**(step or {}), "allow_restricted": True}
            return fn(c, step, self.spec, result)
        if lever.name == RECIPE_LEVER:
            return self._recipe_blend(c, lever.step, result, out)
        if lever.name == DROP_LEVER:
            return self._drop_weak_legs(c, decision, result, out)
        if lever.name == SIBLING_LEVER:
            return self._swap_sibling(c, lever.step or {}, out)
        parts = self._parts(c, getattr(self, "_outcomes", None)
                            or self.memory.candidate_outcomes())
        if lever.name == REWEIGHT_LEVER and sum(r["result"] is not None for r in parts) < 2:
            raise LeverNotApplicable("fewer than two parts of the alpha were measured alone")
        if self.llm is None:
            raise LeverNotApplicable("needs the model, and no model is configured")
        partners = None
        if lever.name == BLEND_LEVER:
            if not lever.step:   # listed under another class: the prod_correlation step
                lever = dataclasses.replace(lever, step=self._blend_step())
            partners = self._partners(c, lever.step)
            if not partners:
                raise LeverNotApplicable("no partner field from another dataset in the "
                                         f"{c.region} delay-{c.delay} catalog")
        out.notes.append(f"{lever.name}: {MODEL_LEVERS_NOTE}")
        pool = pool if lever.name == "orthogonalize_against_pool" else None
        examples = successful_examples(events, decision.failure_class,
                                       self.learning.examples_in_prompt, region=c.region)
        failing = sorted(failing_classes(decision, result) | {decision.failure_class})
        user = repair_user(c, lever, decision, _metrics(result), pool, self.spec.operators,
                           failing=failing, examples=examples,
                           partners=[_partner_line(f, m) for f, m in partners] if partners else None,
                           tried_partners=(tried_partners(
                               c, getattr(self, "_outcomes", None)
                               or self.memory.candidate_outcomes(), self.spec)
                               if partners else None),
                           lessons=self._lessons_for(c),
                           parts=legs.part_lines(parts) if parts else None,
                           recipes=(legs.recipe_lines(self._recipes())
                                    if lever.name in (BLEND_LEVER, REWEIGHT_LEVER, "model_repair")
                                    else None),
                           power_pool=self.spec.power_pool if c.track == POWER_POOL else None)
        try:
            reply, calls = ask_json(self.llm, repair_system(self.context), user,
                                    max_output=self.max_output)
        except GenerationError as exc:
            out.llm_calls += 2
            raise LeverNotApplicable(f"model reply unusable: {exc}") from exc
        except ModelDown as exc:
            raise LeverNotApplicable(f"no model available: {exc}") from exc
        out.llm_calls += calls
        expr = reply.get("expression") if isinstance(reply, dict) else None
        if not isinstance(expr, str) or not expr.strip():
            raise LeverNotApplicable("model reply had no expression")
        a = analyze(expr.strip(), self.spec, datafields=self._fields(c), limits=self.limits)
        if not a.ok:
            raise LeverNotApplicable("model expression failed validation: " + "; ".join(a.errors))
        if partners is not None:
            # the reply is the partner signal alone; the blend is built here
            allowed = {f for f, _ in partners}
            if not expression_fields(expr.strip(), self.spec) & allowed:
                raise LeverNotApplicable("partner signal uses none of the listed fields of "
                                         "another dataset")
            weight = blend_weight(lever.step, result)
            out.notes.append(f"{lever.name}: partner weight {weight}")
            try:
                expr = build_blend(c.expression, expr.strip(), self.spec,
                                   weight=weight)
            except FastExprError as exc:
                raise LeverNotApplicable(f"cannot build the blend: {exc}") from exc
            return dataclasses.replace(c, expression=expr,
                                       model=getattr(self.llm, "model", c.model))
        changes = {"expression": expr.strip(), "model": getattr(self.llm, "model", c.model)}
        decay, neut = reply.get("decay"), reply.get("neutralization")
        if decay is not None:
            if isinstance(decay, int) and not isinstance(decay, bool) and 0 <= decay <= 512:
                changes["decay"] = decay
            else:
                out.notes.append(f"{lever.name}: ignored model decay {decay!r}")
        if neut is not None:
            if neut in neutralizations_for(c.region):
                changes["neutralization"] = neut
            else:
                out.notes.append(f"{lever.name}: ignored model neutralization {neut!r}")
        new = dataclasses.replace(c, **changes)
        if (new.expression, new.decay, new.neutralization) == (c.expression, c.decay,
                                                               c.neutralization):
            raise LeverNotApplicable("model returned the expression unchanged")
        return new

    def _child(self, parent: CandidateRecord, repaired: CandidateRecord,
               lever: str) -> CandidateRecord | None:
        child = assign_lineage(repaired, parent, lever=lever)
        child = dataclasses.replace(child, candidate_id=f"{parent.candidate_id}_r{child.generation}")
        try:
            child.validate()
        except SchemaError:
            return None
        a = analyze(child.expression, self.spec, datafields=self._fields(child),
                    limits=self.limits)
        return child if a.ok else None

    def _fields(self, c: CandidateRecord):
        return catalog_for(self.markets, self.datafields, c.region, c.delay)

    def _lessons_for(self, c: CandidateRecord) -> list[str]:
        from .lessons import for_agent   # lessons.py imports this module
        meta = self.field_meta.get((c.region, c.delay), self.field_meta.get(None)) or {}
        return for_agent(self.lessons, "repair", c.region, dataset_category(c.dataset, meta))

    def _blend_step(self) -> Mapping:
        """blend_other_dataset's step where the playbook spells it out (prod_correlation)."""
        return next((lv.step for levers in self.playbook.entries.values() for lv in levers
                     if lv.name == BLEND_LEVER and lv.step), {})

    def _meta(self, region: str, delay: int) -> Mapping:
        return self.field_meta.get((region, delay), self.field_meta.get(None)) or {}

    def _recipes(self) -> list[dict]:
        outcomes = getattr(self, "_outcomes", None) or self.memory.candidate_outcomes()
        return legs.recipes(outcomes, self._meta, self.spec)

    def _parts(self, c: CandidateRecord, outcomes: list[dict]) -> list[dict]:
        """Parts of ``c`` with their alone results; when none of its parts was measured,
        those of its nearest ancestor whose parts were (a fix such as a backfill changes
        the parts' text, not what they are)."""
        n = self.learning.leg_tests or 3
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        node = c
        for _ in range(20):
            rows = legs.part_results(node, outcomes, self.spec, n)
            if any(r["result"] is not None for r in rows):
                if node is not c:
                    for r in rows:
                        r["settings"] = (r["settings"] or "") + f"; parts of ancestor {node.candidate_id}"
                return rows
            o = by_id.get(node.parent_id) if node.parent_id else None
            if o is None:
                return legs.part_results(c, outcomes, self.spec, n)
            node = o["candidate"]
        return []

    def _feasible(self, options: list, candidate: CandidateRecord, decision: DecisionRecord,
                  result: ResultRecord | None, out: RepairOutcome) -> list:
        """``options`` without the levers that cannot close this alpha's gap
        (feasibility.py), each left out with a note."""
        cfg = self.learning.feasibility
        if not cfg.enabled:
            return options
        failing = failing_classes(decision, result) | {decision.failure_class}
        sign_first = any(r.startswith(SIGN_FIRST) for r in decision.reasons)
        kept = []
        for d, lever in options:
            why = feasibility.blocked(lever.name, mechanical=_mechanical(lever.name),
                                      decision=decision, result=result, failing=failing,
                                      sign_first=sign_first, config=cfg)
            if why:
                out.notes.append(f"{lever.name}: not feasible: {why}")
            else:
                kept.append((d, lever))
        return kept

    def _part_base(self, c: CandidateRecord, outcomes: list[dict]) -> CandidateRecord:
        """The alpha whose parts ``c`` is made of: for a blend (build_blend shape) its
        nearest ancestor that is not a blend, else ``c`` itself."""
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        node = c
        for _ in range(20):
            if legs.blend_partner(node.expression, self.spec) is None:
                return node
            o = by_id.get(node.parent_id) if node.parent_id else None
            if o is None:
                return c
            node = o["candidate"]
        return c

    def _drop_weak_legs(self, c: CandidateRecord, decision: DecisionRecord,
                        result: ResultRecord | None, out: RepairOutcome) -> CandidateRecord:
        """``c`` without its weak parts, by their alone results (legs.part_weakness): for a
        sub-universe failure the parts with too little large-cap Sharpe, else the parts that
        add nothing to the part that carries the alpha. A blend is rebuilt on the kept parts
        with the same partner and weight. Kept parts are combined as rank sums (build_blend
        at weight 1)."""
        outcomes = getattr(self, "_outcomes", None) or self.memory.candidate_outcomes()
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        base = self._part_base(c, outcomes)
        rows = self._parts(base, outcomes)
        if len(rows) < 2:
            raise LeverNotApplicable("the alpha has fewer than two parts")
        failing = failing_classes(decision, result) | {decision.failure_class}
        sub_mode = "sub_universe" in failing and feasibility.limit_share(result) is not None
        base_result = result if base is c else (by_id.get(base.candidate_id) or {}).get("result")
        weak, why = [], ""
        if "japan" in failing:
            weak, why = legs.part_weakness(
                rows, sub_mode=False, limit_share=None, whole_sharpe=None,
                config=self.learning.feasibility, check=JAPAN_CHECK)
        if not weak:
            weak, why2 = legs.part_weakness(
                rows, sub_mode=sub_mode, limit_share=feasibility.limit_share(result),
                whole_sharpe=getattr(base_result, "sharpe", None),
                config=self.learning.feasibility)
            why = why2 if not why else f"{why}; {why2}"
        if not weak:
            raise LeverNotApplicable(why)
        kept = [r["part"] for i, r in enumerate(rows) if i not in weak]
        expr = kept[0]
        try:
            for part in kept[1:]:
                expr = build_blend(expr, part, self.spec, weight=1.0)
            if base is not c:
                bp = legs.blend_partner(c.expression, self.spec)
                if bp is None:
                    raise LeverNotApplicable("cannot read the blend's partner")
                expr = build_blend(expr, bp[0], self.spec, weight=bp[1])
        except FastExprError as exc:
            raise LeverNotApplicable(f"cannot rebuild without the weak parts: {exc}") from exc
        out.notes.append(f"{DROP_LEVER}: dropped part(s) "
                         f"{', '.join(str(i + 1) for i in weak)} of {len(rows)} ({why})")
        return dataclasses.replace(
            c, expression=expr,
            hypothesis=f"[drop parts {','.join(str(i + 1) for i in weak)}: {why}] "
                       f"{c.hypothesis or ''}".strip())

    def _breadth_proof(self, ds: str, c: CandidateRecord, result, outcomes: list[dict],
                       meta: Mapping, proven: set[str], min_sharpe: float,
                       out: RepairOutcome) -> str:
        """"blend", "test" (partner-alone first) or "skip" for a breadth dataset, from our
        alphas in this market that read only that dataset's fields."""
        rows = []
        for o in outcomes:
            k, r = o["candidate"], o["result"]
            if k.region != c.region or k.delay != c.delay or r is None \
                    or r.status != "complete" or r.sharpe is None:
                continue
            f = feasibility.signal_fields(k.expression, self.spec)
            if f and all((meta.get(x) or {}).get("dataset") == ds for x in f):
                rows.append(r)
        if feasibility.sub_failing(result) and self.learning.feasibility.enabled:
            share = feasibility.limit_share(result)
            ratios = [x for r in rows if (x := feasibility.ratio(r)) is not None]
            if share and ratios and max(ratios) < share:
                out.notes.append(f"breadth blend: {ds} measured alone in {c.region} with "
                                 f"sub-universe ratio {max(ratios):.2f} < limit share "
                                 f"{share:.2f}")
                return "skip"
        best = max((abs(r.sharpe) for r in rows), default=None)
        if best is not None and best >= min_sharpe:
            return "blend"
        if ds in proven:
            return "blend"
        if not self.learning.feasibility.enabled:
            return "blend"
        if best is not None:
            out.notes.append(f"breadth blend: {ds} alone in {c.region} reached |Sharpe| "
                             f"{best:.2f} < {min_sharpe:g}; not blended")
            return "skip"
        return "test"

    def _partner_test(self, c: CandidateRecord, result: ResultRecord | None,
                      outcomes: list[dict], out: RepairOutcome) -> list[CandidateRecord]:
        """A blend failing sub-universe whose partner was never measured alone in this market
        gets one partner-alone test (its sub-universe ratio decides later blends)."""
        if not self.learning.feasibility.enabled or not feasibility.sub_failing(result):
            return []
        bp = legs.blend_partner(c.expression, self.spec)
        if bp is None:
            return []
        fields = feasibility.signal_fields(bp[0], self.spec)
        if not fields or feasibility.measured_alone(fields, c.region, c.delay, outcomes,
                                                    self.spec):
            return []
        if any(o["candidate"].lever == blend_planner.PARTNER_ALONE and
               feasibility.signal_fields(o["candidate"].expression, self.spec) == fields
               and o["candidate"].region == c.region and o["candidate"].delay == c.delay
               for o in outcomes):
            return []   # already queued or tested
        meta = self._meta(c.region, c.delay)
        ds = legs._datasets(set(fields), meta, self.spec)
        new = dataclasses.replace(
            c, expression=_rank_text(bp[0], self.spec),
            dataset=sorted(ds)[0] if len(ds) == 1 else c.dataset,
            hypothesis=f"Partner-alone test of the blend partner of {c.candidate_id}: its "
                       f"sub-universe ratio says whether it can fix the blend's sub-universe "
                       f"failure.")
        child = self._child(c, new, blend_planner.PARTNER_ALONE)
        if child is None:
            return []
        out.notes.append(f"{blend_planner.PARTNER_ALONE}: the blend's partner, never measured "
                         f"alone in {c.region}")
        return [child]

    def _leg_tests(self, c: CandidateRecord, outcomes: list[dict], room: int,
                   out: RepairOutcome, source: CandidateRecord | None = None
                   ) -> list[CandidateRecord]:
        """One child per part of ``source`` (default ``c``; the blend's base for a
        sub-universe failure with Sharpe to spare), each the part alone (legs.py), once per
        lineage; the children are ``c``'s, on its settings."""
        n = self.learning.leg_tests
        if n <= 0 or room <= 0 or c.lever == LEG_LEVER:
            return []
        src = source or c
        if legs.blend_partner(src.expression, self.spec) is not None:
            # a blend's parts are its base (measured: an ancestor) and its partner
            # (_partner_test); testing them again repeats those simulations
            return []
        cands = {o["candidate"].candidate_id: o["candidate"] for o in outcomes}
        cands[c.candidate_id] = c
        root = lineage_root(c.candidate_id, cands)
        if any(o["candidate"].lever == LEG_LEVER
               and lineage_root(o["candidate"].candidate_id, cands) == root for o in outcomes):
            return []
        meta = self._meta(c.region, c.delay)
        kids = []
        for i, leg in enumerate(legs.split_legs(src.expression, self.spec, n), 1):
            ds = legs._datasets(expression_fields(leg, self.spec), meta, self.spec)
            new = dataclasses.replace(
                c, expression=leg, dataset=sorted(ds)[0] if len(ds) == 1 else c.dataset,
                hypothesis=f"Part test: part {i} of {src.candidate_id} alone, to see which part "
                           f"carries the alpha and which one fails. {c.hypothesis or ''}".strip())
            child = self._child(c, new, LEG_LEVER)
            if child is not None:
                kids.append(child)
                out.notes.append(f"{LEG_LEVER}: part {i} of "
                                 f"{len(legs.split_legs(src.expression, self.spec, n))}"
                                 + (f" of base {src.candidate_id}" if src is not c else ""))
        return kids

    def _swap_sibling(self, c: CandidateRecord, step: Mapping,
                      out: RepairOutcome) -> CandidateRecord:
        """A field that carries BRAIN's concentration failure in this market swapped for a
        sibling that does not (siblings.py)."""
        outcomes = getattr(self, "_outcomes", None) or self.memory.candidate_outcomes()
        meta = self._meta(c.region, c.delay)
        parts = tuple(step.get("variant_parts", siblings.DEFAULT_VARIANT_PARTS))
        try:
            fields = expression_fields(c.expression, self.spec)
        except FastExprError as exc:
            raise LeverNotApplicable(f"expression does not parse: {exc}") from exc
        pick = siblings.choose(fields, meta,
                               siblings.records(outcomes, c.region, c.delay, self.spec),
                               alone=siblings.records(outcomes, c.region, c.delay, self.spec,
                                                      alone=True),
                               min_fails=int(step.get("min_fails", 1)), variant_parts=parts)
        if pick is None:
            raise LeverNotApplicable("no field of the alpha fails the concentration check "
                                     "on its own (alphas reading only it) more often than "
                                     "it passes and has a sibling that does not")
        field, sib, why = pick
        stmts = tuple(_rename(x, {field: sib}) for x in parse(c.expression))
        out.notes.append(f"{SIBLING_LEVER}: {field} -> {sib} ({why})")
        return dataclasses.replace(c, expression=render(stmts))

    def _recipe_blend(self, c: CandidateRecord, step: Mapping, result,
                      out: RepairOutcome) -> CandidateRecord:
        """An accepted blend's partner from this market blended into ``c`` (legs.py)."""
        outcomes = getattr(self, "_outcomes", None) or self.memory.candidate_outcomes()
        by_id = {o["candidate"].candidate_id: o for o in outcomes}
        meta = self._meta(c.region, c.delay)
        try:
            own = legs._datasets(expression_fields(c.expression, self.spec), meta, self.spec)
        except FastExprError as exc:
            raise LeverNotApplicable(f"expression does not parse: {exc}") from exc
        own.add(c.dataset)
        tried = legs.tried_partner_texts(c, by_id)
        fields = self._fields(c)
        for rec in legs.recipes(outcomes, self._meta, self.spec):
            if (rec["region"], rec["delay"]) != (c.region, c.delay) \
                    or rec["partner_dataset"] in own:
                continue
            key = normalize_expression(rec["partner"])
            if key in tried:
                continue
            if fields and not expression_fields(rec["partner"], self.spec) <= set(fields) \
                    | set(self.spec.base_fields) | set(self.spec.groups):
                continue
            if self.learning.feasibility.enabled and (bad := feasibility.partner_check(
                    rec["partner"], c.region, c.delay, outcomes, self.spec, result)):
                out.notes.append(f"{RECIPE_LEVER}: {rec['candidate_id']}'s partner: {bad}")
                continue
            weight = blend_weight(step, result)
            try:
                expr = build_blend(c.expression, rec["partner"], self.spec,
                                   weight=weight)
            except (FastExprError, LeverNotApplicable) as exc:
                out.notes.append(f"{RECIPE_LEVER}: cannot blend {rec['candidate_id']}'s "
                                 f"partner: {exc}")
                continue
            out.notes.append(f"{RECIPE_LEVER}: partner of accepted {rec['candidate_id']} "
                             f"({rec['partner_dataset']}), weight {weight}")
            return dataclasses.replace(
                c, expression=expr,
                hypothesis=f"[recipe {key}] {c.hypothesis or ''} Blended with the "
                           f"{rec['partner_dataset']} partner of the accepted "
                           f"{rec['candidate_id']} in this market.".strip())
        raise LeverNotApplicable(f"no untried partner from an accepted blend in {c.region} "
                                 f"delay {c.delay} that uses other data")

    def _partners(self, c: CandidateRecord, step: Mapping) -> list[tuple[str, dict]]:
        """Shortlist of partner fields for blend_other_dataset in the alpha's market."""
        meta = self.field_meta.get((c.region, c.delay), self.field_meta.get(None)) or {}
        if not meta:
            return []
        try:
            used = expression_fields(c.expression, self.spec)
        except FastExprError:
            return []
        own = {c.dataset} | {(meta.get(f) or {}).get("dataset") for f in used
                             if f not in self.spec.base_fields}
        pct, low = self.crowding
        crowded = crowded_fields(meta, pct, low, exclude=self.spec.base_fields)
        # heavily used fields (generator.yaml crowding.heavy_alphas) are no partners either:
        # a partner must add information production alphas do not have
        crowded |= heavily_used(meta, getattr(self.generator_config, "heavy_alphas", None),
                                self.spec.base_fields)
        cfg = self.generator_config
        return partner_fields(meta, own - {None}, self.spec, crowded=crowded,
                              exclude_categories=step.get("exclude_categories", ("pv", "risk")),
                              min_coverage=step.get("min_coverage", 0.5),
                              min_alphas=step.get("min_alphas", 5),
                              per_dataset=step.get("per_dataset", 8),
                              max_fields=step.get("max_fields", 48),
                              topics=step.get("topics", ""),
                              role=lambda f: field_role(f, meta, cfg),
                              prefer_low_usage=bool(step.get("prefer_low_usage", False)),
                              value_share=float(step.get("value_share", 0.0) or 0.0))


def _rank_text(expression: str, spec: FastExprSpec) -> str:
    """``expression`` with its final value wrapped in rank() (unless it is already a rank)."""
    stmts = parse(expression)
    final = stmts[-1]
    if not _is_rank(final):
        _need_op(spec, "rank")
        final = Call("rank", (final,), ())
    return render(stmts[:-1] + (final,))


def _mechanical(name: str) -> bool:
    parts = combo_parts(name)
    return name in MECHANICAL or name in (RECIPE_LEVER, DROP_LEVER, SIBLING_LEVER) or bool(
        parts and all(x in MECHANICAL for x in parts))


def _partner_line(f: str, m: dict) -> str:
    desc = " ".join((m.get("description") or "").split())[:100]
    ds = f"dataset {m.get('dataset')} ({m.get('category')}"
    if m.get("dataset_value_score") is not None:
        ds += f", value {m['dataset_value_score']:g}"
    if m.get("dataset_alpha_count") is not None:
        ds += f", {int(m['dataset_alpha_count']):,} BRAIN alphas"
    return (f"{f} | {ds}) | {m.get('type')} | "
            f"{m.get('alpha_count')} BRAIN alphas | {desc}")

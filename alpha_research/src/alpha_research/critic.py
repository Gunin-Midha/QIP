"""Critic and Debate judge: review candidates before a BRAIN simulation is spent.

Critic
1. Rule checks, no model:
   - blocking: a time-series operator with a window (2nd positional argument) of zero or
     less. A negative ``ts_delay`` reads the future; zero is meaningless.
   - revise (fresh alphas): a sparse field (news/sentiment category or low coverage,
     ``SparseFieldRule``) reaches a ts_* operator without a backfill; the rule writes the
     revision (the field wrapped in ts_backfill) and it stands unless the model writes its
     own revision or drops the alpha.
   - advisory: the final expression is not cross-sectionally normalized (its outermost
     operator, ignoring a leading minus, is not rank, zscore, scale, normalize, quantile,
     winsorize or a group_* operator), or a window is longer than 512 days, or the
     neutralization is NONE (the alpha keeps a market bet; run 2's cash-flow alpha looked
     strong only because of it), or a fresh alpha starts from a factor neutralization (its
     reason is in the rationale), or a fresh alpha reads only price/volume data (base
     fields and datasets of a ``critic.price_volume_categories`` category): such signals
     are the most common production alphas, so they tend to fail PROD_CORRELATION (EUR
     reversal, 2026-11-15: 0.70-0.76 in every reshaping; 0.645 once blended 1:1 with
     analyst revisions). Advisory issues never block: they inform the reviews.
2. Model review (``critic.use_model``): one call per batch sees each candidate, its
   hypothesis and rationale, and the rule issues, and answers simulate, revise or drop,
   with issues and optionally a revised expression and, with revise, a neutralization
   allowed in the region (to undo a factor neutralization or NONE whose reason does not
   hold). A revision must pass
   ``fastexpr.analyze`` or it is discarded. If the model is off or its reply is unusable,
   the verdict comes from the rules: drop on a blocking issue, otherwise simulate.

Debate judge
Candidates the Critic did not clear (revise or drop) go to the judge, who weighs the
Generator's case (hypothesis and rationale) against the Critic's issues and rules simulate,
revise (only offered when a valid revision exists) or drop. One call per batch. Without the
model the Critic's verdict stands, except that revise becomes simulate when no valid
revision exists.

Repair children skip the model review and the judge (``review_and_debate``): they get the
rule checks only, so the lever learner sees exactly what the lever changed.

A revision becomes a new candidate ``<id>_c1`` with ``lever="critic_revision"``, the
original as parent and ``generation + 1``. The original is not simulated.

Generated text is untrusted: candidate fields are wrapped in <candidate> tags marked as data.
The prompts are in prompts.py (critic_system / critic_user, judge_system / judge_user).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Collection, Mapping

from .fastexpr import (Assign, Binary, Call, ComplexityLimits, FastExprError, FastExprSpec,
                       Name, Num, Unary, analyze, catalog, catalog_for, parse, render)
from .generator import GenerationError, ask_json
from .llm import LLMClient, ModelDown
from .prompts import critic_system, critic_user, judge_system, judge_user
from .research_loop import assign_lineage
from .schemas import GROUP_NEUTRALIZATIONS, CandidateRecord, SchemaError, neutralizations_for

VERDICTS = ("simulate", "revise", "drop")
NORMALIZERS = {"rank", "zscore", "scale", "normalize", "quantile", "winsorize"}
LONG_WINDOW_DAYS = 512   # about two years of trading days; advisory only

@dataclass(frozen=True)
class Issue:
    severity: str   # "blocking" or "advisory"
    text: str


@dataclass
class Review:
    candidate_id: str
    verdict: str
    issues: list[str] = field(default_factory=list)
    revised: CandidateRecord | None = None
    source: str = "rules"            # "rules" or "model"
    blocking: bool = False           # a blocking rule issue: neither model may clear it


@dataclass(frozen=True)
class SparseFieldRule:
    """Which fields have a value on few days (``config/agents.yaml`` critic.sparse_fields):
    news, sentiment and similar event datasets (BRAIN reports their coverage as the share of
    stocks ever covered, 85% for a story-based JPN sentiment field), or low coverage."""
    categories: tuple[str, ...] = ()
    coverage_below: float | None = None
    lookback: int = 20

    def fields(self, meta: Mapping[str, Mapping],
               exempt: Collection[str] = ()) -> set[str]:
        """Sparse field ids; ``exempt`` (the base price/volume fields) never count."""
        out = set()
        for f, m in (meta or {}).items():
            if f in exempt:
                continue
            cov = m.get("coverage")
            if m.get("category") in self.categories or (
                    self.coverage_below is not None and isinstance(cov, (int, float))
                    and cov < self.coverage_below):
                out.add(f)
        return out

    @classmethod
    def from_dict(cls, raw) -> "SparseFieldRule | None":
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("critic.sparse_fields must be a mapping")
        cats = raw.get("categories") or []
        cov = raw.get("coverage_below")
        lookback = raw.get("lookback", 20)
        if not isinstance(cats, list) or not all(isinstance(c, str) for c in cats):
            raise ValueError("critic.sparse_fields.categories must be a list of strings")
        if cov is not None and (isinstance(cov, bool) or not isinstance(cov, (int, float))
                                or not 0 <= cov <= 1):
            raise ValueError("critic.sparse_fields.coverage_below must be in [0, 1] or null")
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
            raise ValueError("critic.sparse_fields.lookback must be a positive integer")
        return cls(tuple(cats), None if cov is None else float(cov), lookback)


@dataclass
class Ruling:
    candidate_id: str
    ruling: str
    reason: str
    source: str = "rules"


@dataclass
class ReviewOutcome:
    """What goes on to simulation, and why the rest did not."""
    to_simulate: list[CandidateRecord] = field(default_factory=list)
    dropped: list[tuple[CandidateRecord, str]] = field(default_factory=list)
    reviews: dict[str, Review] = field(default_factory=dict)
    rulings: dict[str, Ruling] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    llm_calls: int = 0


# ---------------------------------------------------------------------------
# rule checks
# ---------------------------------------------------------------------------

def _window_value(node) -> float | None:
    if isinstance(node, Num):
        return float(node.text)
    if isinstance(node, Unary) and node.op == "-" and isinstance(node.operand, Num):
        return -float(node.operand.text)
    return None


def setting_issues(c: CandidateRecord) -> list[Issue]:
    if c.neutralization == "NONE":
        return [Issue("advisory", "neutralization NONE leaves a market bet in the alpha: its "
                                  "Sharpe may come from market direction, not stock selection")]
    if c.lever is None and c.neutralization not in GROUP_NEUTRALIZATIONS:
        # the Generator's own choice (a repair lever's is evidence-driven): its reason is in
        # the rationale for the Critic to weigh
        return [Issue("advisory", f"factor neutralization {c.neutralization} chosen at the "
                                  "start: check the author's reason; it can remove the signal "
                                  "itself when the signal is close to the factor")]
    return []


_BACKFILLS = ("ts_backfill", "group_backfill")


def sparse_unfilled(expression: str, sparse: Collection[str]) -> list[str]:
    """Sparse fields that reach a ``ts_*`` operator (other than a backfill) without a
    backfill around them: on most days most stocks have no value there, so the time-series
    operator returns NaN and a few names carry the whole book (run rs20261112054223: JPN
    sentiment z-scores had CONCENTRATED_WEIGHT 0.5 and turnover 160%). A variable assigned
    from such an expression counts as the field."""
    try:
        stmts = parse(expression)
    except FastExprError:
        return []
    found: list[str] = []
    tainted: dict[str, set] = {}

    def raw(n, filled: bool) -> set:
        """Unfilled sparse names under ``n`` (variables resolved)."""
        if isinstance(n, Name):
            if n.name in tainted:
                return set() if filled else set(tainted[n.name])
            return {n.name} if n.name in sparse and not filled else set()
        if isinstance(n, Call):
            inner = filled or n.name in _BACKFILLS
            got = set()
            for a in (*n.args, *(v for _, v in n.kwargs)):
                got |= raw(a, inner)
            if n.name.startswith("ts_") and n.name not in _BACKFILLS:
                found.extend(sorted(got - set(found)))
            return got
        got = set()
        for attr in ("operand", "left", "right"):
            child = getattr(n, attr, None)
            if child is not None and not isinstance(child, str):
                got |= raw(child, filled)
        return got

    for st in stmts:
        if isinstance(st, Assign):
            tainted[st.name] = raw(st.value, False)
        else:
            raw(st, False)
    return list(dict.fromkeys(found))


def _fill(node, names: set, lookback: int):
    """Wrap each of ``names`` (not already inside a backfill) in ts_backfill(name, lookback)."""
    if isinstance(node, Name):
        return Call("ts_backfill", (node, Num(str(lookback))), ()) if node.name in names else node
    if isinstance(node, Call):
        if node.name in _BACKFILLS:
            return node
        return Call(node.name, tuple(_fill(a, names, lookback) for a in node.args),
                    tuple((k, _fill(v, names, lookback)) for k, v in node.kwargs))
    if isinstance(node, Unary):
        return Unary(node.op, _fill(node.operand, names, lookback))
    if isinstance(node, Binary):
        return Binary(node.op, _fill(node.left, names, lookback), _fill(node.right, names, lookback))
    return node


def backfilled(expression: str, names: Collection[str], lookback: int) -> str:
    stmts = parse(expression)
    out = tuple(Assign(st.name, _fill(st.value, set(names), lookback)) if isinstance(st, Assign)
                else _fill(st, set(names), lookback) for st in stmts)
    return render(out)


# ---------------------------------------------------------------------------
# missing vector values (empty-alpha guard)
# ---------------------------------------------------------------------------

_RANK_LIKE = ("rank", "group_rank", "ts_rank")                  # in [0, 1], median 0.5
_CENTRED = ("zscore", "group_zscore", "ts_zscore", "normalize", "group_neutralize")  # mean 0
_ARITH_CALLS = {"add": "+", "subtract": "-", "multiply": "*"}


def _is_const(node) -> bool:
    return isinstance(node, Num) or (isinstance(node, Unary) and isinstance(node.operand, Num))


def _guarded(node) -> bool:
    """``if_else(is_nan(...), ...)``: the author already chose a value for missing data."""
    return isinstance(node, Call) and node.name == "if_else" and bool(node.args) \
        and _has_call(node.args[0], ("is_nan",))


def _has_call(node, names) -> bool:
    if isinstance(node, Call):
        return node.name in names or any(_has_call(a, names) for a in
                                         (*node.args, *(v for _, v in node.kwargs)))
    return any(_has_call(getattr(node, a), names) for a in ("operand", "left", "right")
               if getattr(node, a, None) is not None and not isinstance(getattr(node, a), str))


def _vector_fields(node, env: dict) -> set:
    """Fields read through a vec_* call under ``node`` with no is_nan fill around them
    (variables resolved through ``env``: name -> such fields)."""
    if _guarded(node):
        return set()
    if isinstance(node, Name):
        return set(env.get(node.name, ()))
    if isinstance(node, Call):
        out = set()
        if node.name.startswith("vec_"):
            out |= {a.name for a in node.args if isinstance(a, Name) and a.name not in env}
        for a in (*node.args, *(v for _, v in node.kwargs)):
            out |= _vector_fields(a, env)
        return out
    out = set()
    for a in ("operand", "left", "right"):
        child = getattr(node, a, None)
        if child is not None and not isinstance(child, str):
            out |= _vector_fields(child, env)
    return out


def _neutral(node, values: dict) -> str | None:
    """The value a part takes for a stock with no data: the median of a rank, the mean of a
    z-score; None when its scale is unknown (then no fill is written)."""
    if isinstance(node, Name) and node.name in values:
        return _neutral(values[node.name], values)
    if isinstance(node, Call):
        if node.name in _RANK_LIKE:
            return "0.5"
        if node.name in _CENTRED:
            return "0"
    return None


def _fill_part(part, values: dict, product: bool):
    """``part`` with its core (constant factors and a minus sign stripped) wrapped in
    if_else(is_nan(core), neutral, core), or None when no neutral value is known (a zero
    in a product would remove the other factors as surely as NaN)."""
    if isinstance(part, Unary) and part.op == "-":
        inner = _fill_part(part.operand, values, product)
        return None if inner is None else Unary("-", inner)
    if isinstance(part, Binary) and part.op == "*":
        if _is_const(part.left):
            inner = _fill_part(part.right, values, product)
            return None if inner is None else Binary("*", part.left, inner)
        if _is_const(part.right):
            inner = _fill_part(part.left, values, product)
            return None if inner is None else Binary("*", inner, part.right)
    if isinstance(part, Call) and part.name == "multiply" and len(part.args) == 2:
        for i in (0, 1):
            if _is_const(part.args[i]):
                inner = _fill_part(part.args[1 - i], values, product)
                if inner is None:
                    return None
                args = list(part.args)
                args[1 - i] = inner
                return Call("multiply", tuple(args), part.kwargs)
    neutral = _neutral(part, values)
    if neutral is None or (product and neutral == "0"):
        return None
    return Call("if_else", (Call("is_nan", (part,), ()), Num(neutral), part), ())


def nan_guarded(expression: str) -> tuple[str, list[str], list[str]]:
    """Give every vec_* part that is added to or multiplied with another signal a value for
    stocks the vector does not cover. NaN + x is NaN, so one unfilled part blanks the whole
    alpha wherever it is missing; BRAIN then holds no positions at all (4 empty alphas in
    memory, IND and CHN, 2026-11-27; their catalog coverage said 0.69-1.0). The filled
    value is the part's own middle (0.5 for a rank, 0 for a z-score), so the other parts
    trade alone where the vector has no value, as in repair_agent.build_blend.

    Returns (expression, fields filled, fields left unfilled because the part's scale is
    unknown). The expression is unchanged when nothing was filled."""
    try:
        stmts = parse(expression)
    except FastExprError:
        return expression, [], []
    env: dict[str, set] = {}       # variable -> unfilled vector fields it carries
    values: dict[str, object] = {}  # variable -> its expression (for the neutral value)
    filled: list[str] = []
    unfixed: list[str] = []

    def walk(node):
        if isinstance(node, Call):
            node = Call(node.name, tuple(walk(a) for a in node.args),
                        tuple((k, walk(v)) for k, v in node.kwargs))
            if node.name in _ARITH_CALLS and len(node.args) >= 2 and not node.kwargs:
                args = fix(list(node.args), node.name == "multiply")
                node = Call(node.name, tuple(args), node.kwargs)
            return node
        if isinstance(node, Unary):
            return Unary(node.op, walk(node.operand))
        if isinstance(node, Binary):
            node = Binary(node.op, walk(node.left), walk(node.right))
            if node.op in ("+", "-", "*"):
                left, right = fix([node.left, node.right], node.op == "*")
                node = Binary(node.op, left, right)
            return node
        return node

    def fix(parts: list, product: bool) -> list:
        tainted = [_vector_fields(p, env) for p in parts]
        if not any(tainted) or not any(not t and not _is_const(p)
                                       for p, t in zip(parts, tainted)):
            return parts   # no vector part, or nothing else that a NaN would blank
        out = []
        for p, t in zip(parts, tainted):
            if not t:
                out.append(p)
                continue
            new = _fill_part(p, values, product)
            if new is None:
                unfixed.extend(sorted(t - set(unfixed)))
                out.append(p)
            else:
                filled.extend(sorted(t - set(filled)))
                out.append(new)
        return out

    new_stmts = []
    for st in stmts:
        if isinstance(st, Assign):
            value = walk(st.value)
            env[st.name] = _vector_fields(value, env)
            values[st.name] = value
            new_stmts.append(Assign(st.name, value))
        else:
            new_stmts.append(walk(st))
    if not filled:
        return expression, [], unfixed
    return render(tuple(new_stmts)), filled, [f for f in unfixed if f not in filled]


PRICE_ONLY_ISSUE = ("reads only price/volume data: such signals are the most common "
                    "production alphas and tend to fail PROD_CORRELATION; a part from another "
                    "dataset (analyst, fundamental, model) at about equal weight lowers it")


def price_volume_only(expression: str, spec: FastExprSpec, price_fields: Collection[str]) -> bool:
    """Every datafield the expression reads is a base field (close, returns, cap, ...) or
    in ``price_fields`` (fields of price/volume datasets)."""
    try:
        stmts = parse(expression)
    except FastExprError:
        return False
    variables = {st.name for st in stmts if isinstance(st, Assign)}
    used: set = set()

    def walk(n):
        if isinstance(n, Name):
            used.add(n.name)
        for a in getattr(n, "args", ()):
            walk(a)
        for _, v in getattr(n, "kwargs", ()):
            walk(v)
        for attr in ("operand", "left", "right", "value"):
            child = getattr(n, attr, None)
            if child is not None and not isinstance(child, str):
                walk(child)

    for st in stmts:
        walk(st)
    fields = used - variables - set(spec.groups) - set(spec.constants)
    return bool(fields) and fields <= set(spec.base_fields) | set(price_fields)


def rule_issues(expression: str) -> list[Issue]:
    try:
        stmts = parse(expression)
    except FastExprError as exc:
        return [Issue("blocking", f"does not parse: {exc}")]
    issues: list[Issue] = []

    def walk(n):
        if isinstance(n, Call):
            if n.name.startswith("ts_") and len(n.args) >= 2:
                w = _window_value(n.args[1])
                if w is not None and w <= 0:
                    issues.append(Issue("blocking", f"{n.name} has window {w:g}: a window must "
                                        "be positive (a negative delay reads future data)"))
                elif w is not None and w > LONG_WINDOW_DAYS:
                    issues.append(Issue("advisory", f"{n.name} window {w:g} is longer than about "
                                        "two years of trading days"))
            for a in n.args:
                walk(a)
            for _, v in n.kwargs:
                walk(v)
        for attr in ("operand", "left", "right", "value"):
            child = getattr(n, attr, None)
            if child is not None and not isinstance(child, str):
                walk(child)

    for s in stmts:
        walk(s)
    final = stmts[-1]
    while isinstance(final, Unary):
        final = final.operand
    if not (isinstance(final, Call) and (final.name in NORMALIZERS or final.name.startswith("group_"))):
        issues.append(Issue("advisory", "final expression is not cross-sectionally normalized "
                            "(no rank/zscore/scale/group_* at the top)"))
    return issues


# ---------------------------------------------------------------------------
# agents
# ---------------------------------------------------------------------------

class Critic:
    def __init__(self, spec: FastExprSpec, *, llm: LLMClient | None = None,
                 datafields: Collection[str] | None = None,
                 markets: Mapping[tuple, Mapping] | None = None,
                 limits: ComplexityLimits | None = None, max_output: int = 4096,
                 context: str = "", sparse: Mapping | None = None, sparse_lookback: int = 20,
                 price_fields: Mapping | None = None, min_decay: Mapping | None = None):
        self.spec = spec
        # region -> smallest decay for a fresh alpha (high trading costs); {} = rule off
        self.min_decay = dict(min_decay or {})
        # {(region, delay) or None: fields of price/volume datasets}; empty = advisory off
        self.price_fields = price_fields or {}
        # {(region, delay) or None: sparse field ids} (SparseFieldRule.fields per market;
        # None = the catalog for markets without their own); empty = rule off
        self.sparse = sparse or {}
        self.sparse_lookback = sparse_lookback
        self.context = context  # prompts.brain_context(config)
        self.llm = llm
        self.datafields = catalog(datafields)  # {id: type}: types check vec_* use
        self.markets = markets  # {(region, delay): typed catalog}, ahead of datafields
        self.limits = limits
        self.max_output = max_output

    def revision(self, original: CandidateRecord, expression,
                 neutralization=None) -> CandidateRecord | None:
        """The revised candidate, or None. ``neutralization`` (optional) must be allowed in
        the region; a revision may change only the neutralization."""
        neut = original.neutralization
        if isinstance(neutralization, str) and neutralization.upper() in \
                neutralizations_for(original.region):
            neut = neutralization.upper()
        if not isinstance(expression, str) or not expression.strip():
            expression = original.expression
        expression = expression.strip()
        if expression == original.expression and neut == original.neutralization:
            return None
        fields = catalog_for(self.markets, self.datafields, original.region, original.delay)
        if not analyze(expression, self.spec, datafields=fields, limits=self.limits).ok:
            return None
        if any(i.severity == "blocking" for i in rule_issues(expression)):
            return None
        child = assign_lineage(dataclasses.replace(original, expression=expression,
                                                   neutralization=neut),
                               original, lever="critic_revision")
        child = dataclasses.replace(child, candidate_id=f"{original.candidate_id}_c1",
                                    model=getattr(self.llm, "model", original.model))
        try:
            child.validate()
        except SchemaError:
            return None
        return child

    def review(self, candidates: list[CandidateRecord], rationales: dict[str, str],
               out: ReviewOutcome, *, use_model: bool = True) -> dict[str, Review]:
        reviews: dict[str, Review] = {}
        for c in candidates:
            issues = rule_issues(c.expression) + setting_issues(c)
            if c.lever is None and self.price_fields:
                pv = self.price_fields.get((c.region, c.delay), self.price_fields.get(None, set()))
                if price_volume_only(c.expression, self.spec, pv):
                    issues.append(Issue("advisory", PRICE_ONLY_ISSUE))
            blocking = any(i.severity == "blocking" for i in issues)
            review = Review(c.candidate_id, "drop" if blocking else "simulate",
                            [i.text for i in issues], blocking=blocking)
            if not blocking and c.lever is None:
                review = self._sparse_review(c, review)
                review = self._decay_review(c, review)
            reviews[c.candidate_id] = review
        if self.llm is None or not use_model or not candidates:
            return reviews
        user = critic_user(candidates, rationales,
                           {cid: r.issues for cid, r in reviews.items()}, self.spec.operators)
        try:
            reply, calls = ask_json(self.llm, critic_system(self.context), user,
                                    max_output=self.max_output)
        except GenerationError as exc:
            out.llm_calls += 2
            out.notes.append(f"critic model reply unusable, rule verdicts used: {exc}")
            return reviews
        except ModelDown as exc:
            out.notes.append(f"critic model down, rule verdicts used: {exc}")
            return reviews
        out.llm_calls += calls
        by_id = {c.candidate_id: c for c in candidates}
        items = reply.get("reviews") if isinstance(reply, dict) else reply
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or item.get("candidate_id") not in by_id:
                continue
            cid, verdict = item["candidate_id"], item.get("verdict")
            if verdict not in VERDICTS:
                continue
            base = reviews[cid]
            if base.blocking and verdict == "simulate":
                verdict = "drop"  # the model cannot clear a blocking rule issue
            issues = base.issues + _issue_texts(item.get("issues"))
            expected = item.get("expected_failure")
            if isinstance(expected, str) and expected.strip() and expected != "none":
                issues.append(f"expected to fail: {expected.strip()}")
            revised = self.revision(by_id[cid], item.get("revised_expression"),
                                    item.get("neutralization"))
            if base.revised is not None and verdict != "drop" and revised is None:
                # the rule's backfill stands unless the model writes its own revision
                verdict, revised = "revise", base.revised
            reviews[cid] = Review(cid, verdict, issues, revised, "model", base.blocking)
        return reviews


    def _sparse_review(self, c: CandidateRecord, review: Review) -> Review:
        sparse = self.sparse.get((c.region, c.delay), self.sparse.get(None, set()))
        names = sparse_unfilled(c.expression, sparse) if sparse else []
        if not names:
            return review
        fixed = self.revision(c, backfilled(c.expression, names, self.sparse_lookback))
        text = (f"sparse field(s) {', '.join(names)} (news/sentiment or low coverage) enter a "
                "ts_* operator without ts_backfill: on most days most stocks have no value, so "
                "few names carry the weight")
        if fixed is None:
            return dataclasses.replace(review, issues=review.issues + [text])
        fixed = dataclasses.replace(fixed, model=c.model)
        return dataclasses.replace(review, verdict="revise", revised=fixed, issues=review.issues
                                   + [f"{text}; revised to ts_backfill(<field>, "
                                      f"{self.sparse_lookback})"])


    def _decay_review(self, c: CandidateRecord, review: Review) -> Review:
        """A fresh alpha in a market with high trading costs (``critic.min_decay``) and a
        smaller decay is revised to that decay (2026-11-28, CHN: median Sharpe -0.33 below
        15% turnover, -0.58 at 15-40%, -1.66 above 40%; about 0.22 of annual return lost per
        unit of daily turnover). Kept on a model revision too (applied to it)."""
        floor = self.min_decay.get(c.region)
        base = review.revised or c
        if floor is None or base.decay is None or base.decay >= floor:
            return review
        text = (f"decay {base.decay} is below {floor}, the smallest decay for {c.region}: "
                f"trading costs there take about 0.22 of annual return per unit of daily "
                f"turnover; revised to decay {floor}")
        if review.revised is not None:
            revised = dataclasses.replace(review.revised, decay=floor)
        else:
            revised = assign_lineage(dataclasses.replace(c, decay=floor), c,
                                     lever="critic_revision")
            revised = dataclasses.replace(revised, candidate_id=f"{c.candidate_id}_c1",
                                          model=c.model)
        try:
            revised.validate()
        except SchemaError:
            return dataclasses.replace(review, issues=review.issues + [text])
        return dataclasses.replace(review, verdict="revise", revised=revised,
                                   issues=review.issues + [text])


class DebateJudge:
    def __init__(self, *, llm: LLMClient | None = None, max_output: int = 2048,
                 context: str = ""):
        self.llm = llm
        self.max_output = max_output
        self.context = context  # prompts.brain_context(config)

    def judge(self, contested: list[CandidateRecord], reviews: dict[str, Review],
              rationales: dict[str, str], out: ReviewOutcome) -> dict[str, Ruling]:
        rulings = {}
        for c in contested:
            r = reviews[c.candidate_id]
            if r.verdict == "revise" and r.revised is None:
                rulings[c.candidate_id] = Ruling(c.candidate_id, "simulate",
                                                 "revision suggested but none was valid")
            else:
                rulings[c.candidate_id] = Ruling(c.candidate_id, r.verdict, "critic verdict stands")
        if self.llm is None or not contested:
            return rulings
        items = []
        for c in contested:
            r = reviews[c.candidate_id]
            items.append((c, rationales.get(c.candidate_id), r.issues, r.verdict,
                          r.revised.expression if r.revised else None))
        try:
            reply, calls = ask_json(self.llm, judge_system(self.context), judge_user(items),
                                    max_output=self.max_output)
        except GenerationError as exc:
            out.llm_calls += 2
            out.notes.append(f"judge model reply unusable, critic verdicts used: {exc}")
            return rulings
        except ModelDown as exc:
            out.notes.append(f"judge model down, critic verdicts used: {exc}")
            return rulings
        out.llm_calls += calls
        ids = {c.candidate_id for c in contested}
        items = reply.get("rulings") if isinstance(reply, dict) else reply
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or item.get("candidate_id") not in ids:
                continue
            cid, ruling = item["candidate_id"], item.get("ruling")
            if ruling not in VERDICTS:
                continue
            if ruling == "revise" and reviews[cid].revised is None:
                continue
            if ruling == "simulate" and reviews[cid].blocking:
                continue  # a blocking rule issue cannot be overruled
            reason = item.get("reason") or item.get("decisive_point") or ""
            rulings[cid] = Ruling(cid, ruling, str(reason)[:300], "model")
        return rulings


def _issue_texts(items) -> list[str]:
    """Model issues as strings: ``{"category", "detail"}`` objects or plain strings."""
    out = []
    for i in items if isinstance(items, list) else []:
        if isinstance(i, dict):
            detail = str(i.get("detail") or "").strip()
            if detail:
                cat = str(i.get("category") or "").strip()
                out.append(f"{cat}: {detail}" if cat else detail)
        elif isinstance(i, str) and i.strip():
            out.append(i.strip())
    return out


def review_and_debate(candidates: list[CandidateRecord], rationales: dict[str, str],
                      critic: Critic, judge: DebateJudge) -> ReviewOutcome:
    """Critic, then the judge on contested candidates. Returns what to simulate. Repair
    children (any candidate with a lever) get the rule checks only: a model revision on top
    of a repair would change two things at once and blur what the lever did."""
    out = ReviewOutcome()
    fresh = [c for c in candidates if c.lever is None]
    out.reviews = critic.review(fresh, rationales, out)
    out.reviews.update(critic.review([c for c in candidates if c.lever is not None],
                                     rationales, out, use_model=False))
    contested = [c for c in candidates if out.reviews[c.candidate_id].verdict != "simulate"]
    out.rulings = judge.judge(contested, out.reviews, rationales, out)
    for c in candidates:
        ruling = out.rulings.get(c.candidate_id)
        decision = "simulate" if ruling is None else ruling.ruling
        if decision == "simulate":
            out.to_simulate.append(c)
        elif decision == "revise":
            out.to_simulate.append(out.reviews[c.candidate_id].revised)
        else:
            reason = ruling.reason if ruling else "dropped"
            issues = "; ".join(out.reviews[c.candidate_id].issues)
            out.dropped.append((c, f"{reason} ({issues})" if issues else reason))
    return out

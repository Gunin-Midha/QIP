"""Power Pool alphas.

Theme runs (owner 2026-12-02) make Power Pool alphas on purpose: candidates with
``track="power_pool"`` are judged by ``Config.for_track`` (thresholds.yaml ``power_pool``),
must fit BRAIN's shape (``shape_problems``: <= 8 operators, <= 3 data fields) before they
reach BRAIN, and carry their submission description in the hypothesis
(``description_problems``: the Idea / Rationale for data used / Rationale for operators
used template, >= 100 characters).

Regular alphas that happen to qualify are recorded only (owner, 2026-11-15):

BRAIN accepted ``rs20261115045859r01a60_001`` (CHN, BRAIN alpha XgaP3Rpl, Sharpe 1.23,
fitness 0.92) into its Power Pool although our pipeline rejected it: BRAIN marked the
regular-alpha checks it missed (LOW_SHARPE against 2.07, LOW_FITNESS, LOW_2Y_SHARPE,
LOW_RETURNS) WARNING, not FAIL, and every check it ruled on passed, POWER_POOL_CORRELATION
included. Its rules are not otherwise known to us, so this module only tags such alphas
for the owner to submit by hand; decisions, repairs and the Director's rewards are
unchanged.

A result is a Power Pool candidate when
1. it is complete and was not accepted as a regular alpha;
2. BRAIN evaluated POWER_POOL_CORRELATION for it and did not fail it;
3. no other BRAIN check failed, apart from the submission-only ones
   (``gates.submission_checks``: daily quota, theme matches, the Power Pool description,
   which we write at submission);
4. at least one regular-alpha check was WARNING (the note ``brain_api.translate`` writes:
   ``brain_check_not_counted: <CHECK>='WARNING'``): the alpha misses the regular bar only
   softly.
"""

from __future__ import annotations

import re
from typing import Collection

from .schemas import POWER_POOL, CandidateRecord, DecisionRecord, ResultRecord

PREFIX = "power_pool_candidate"
CHECK = "POWER_POOL_CORRELATION"
_WARNING = re.compile(r"brain_check_not_counted: ([A-Z0-9_.]+)='WARNING'")
DESCRIPTION_MIN = 100   # BRAIN's POWER_POOL_DESCRIPTION_LENGTH limit seen on our account


def regular_outcomes(rows):
    """``MemoryStore.candidate_outcomes()`` rows of regular alphas only: Power Pool alphas
    are judged on another bar, so regular lessons and lever learning leave them out."""
    return [r for r in rows if getattr(r["candidate"], "track", None) != POWER_POOL]


def warned_checks(result: ResultRecord, ignore: Collection[str] = ()) -> list[str]:
    """BRAIN checks reported as WARNING, in note order, ``ignore`` left out."""
    found = [m.group(1) for n in result.notes for m in [_WARNING.search(n)] if m]
    return [c for c in dict.fromkeys(found) if c not in set(ignore)]


def candidate_reason(result: ResultRecord | None, decision: DecisionRecord | None,
                     submission_checks: Collection[str] = ()) -> str | None:
    """The tag text when the result is a Power Pool candidate (see module), else None."""
    if result is None or result.status != "complete":
        return None
    if decision is not None and decision.decision == "accept":
        return None
    if CHECK not in result.check_values or result.checks.get(CHECK) is False:
        return None
    submission = set(submission_checks) - {CHECK}
    if any(ok is False and name not in submission for name, ok in result.checks.items()):
        return None
    warned = warned_checks(result, submission)
    if not warned:
        return None
    pool = "passes" if result.checks.get(CHECK) is True else "not computed yet"
    return (f"{PREFIX}: every BRAIN check passes; regular-alpha checks only warned "
            f"({', '.join(warned)}); {CHECK} {pool}. Recorded only: submit by hand if wanted")


def brain_alpha_id(result: ResultRecord) -> str | None:
    for n in result.notes:
        if n.startswith("brain_alpha_id: "):
            return n.split(": ", 1)[1].strip()
    return None


def describe(c: CandidateRecord, r: ResultRecord, ignore: Collection[str] = ()) -> str:
    """One console line for a candidate (``ignore``: the submission-only checks)."""
    stats = ", ".join(f"{k} {v:.2f}" for k, v in (("Sharpe", r.sharpe), ("fitness", r.fitness))
                      if v is not None)
    alpha = brain_alpha_id(r)
    return (f"power pool candidate: {c.candidate_id}"
            + (f" (BRAIN alpha {alpha})" if alpha else "")
            + f", {c.region} {c.universe} delay {c.delay}: {stats}; warned: "
            + ", ".join(warned_checks(r, set(ignore) - {CHECK})))


# ---------------------------------------------------------------------------
# Power Pool alphas made on purpose (track "power_pool")

ACCEPT_PREFIX = "power_pool_accept"
# BRAIN's description template (POWER_POOL_DESCRIPTION_FORMAT; the owner's submitted
# Jj3oN3Oe used these labels, each followed by its text on the same line)
DESCRIPTION_LABELS = ("Idea:", "Rationale for data used:", "Rationale for operators used:")


def description_problems(text: str | None) -> list[str]:
    """What keeps ``text`` from being a Power Pool description: each template label once,
    in order, with text after it, and at least ``DESCRIPTION_MIN`` characters."""
    text = (text or "").strip()
    problems = []
    pos = -1
    for label in DESCRIPTION_LABELS:
        i = text.find(label)
        if i < 0:
            problems.append(f"description lacks '{label}'")
            continue
        if i < pos:
            problems.append(f"'{label}' is out of order")
        pos = i
    if not problems:
        parts = re.split("|".join(re.escape(x) for x in DESCRIPTION_LABELS), text)[1:]
        if any(len(p.strip()) < 15 for p in parts):
            problems.append("a description part is empty or too short")
    if len(text) < DESCRIPTION_MIN:
        problems.append(f"description has {len(text)} characters, BRAIN asks for "
                        f">= {DESCRIPTION_MIN}")
    return problems


def description_text(text: str | None) -> str:
    """The description to paste at submission: the template part of the hypothesis (rule
    tags and notes the agents added before or after it left out), one label per line."""
    text = (text or "").strip()
    i = text.find(DESCRIPTION_LABELS[0])
    if i < 0:
        return text
    body = text[i:]
    for label in DESCRIPTION_LABELS[1:]:
        body = re.sub(r"\s*" + re.escape(label), "\n" + label, body, count=1)
    # anything an agent appended after the last part, on its own line, is dropped
    return body.split("\n\n")[0].strip()


_TAG = re.compile(r"\[[^\]]*\]")
_CALL = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_NAME = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_]*\s*[(=])")


def brain_description(c: CandidateRecord) -> str | None:
    """The description sent to BRAIN with the alpha (PATCH /alphas/<id>; owner
    2026-12-03: BRAIN computes PROD/SELF correlation only for an alpha with a description).
    A hypothesis already in the Power Pool template is sent as that template; otherwise one
    is composed: Idea = the hypothesis without rule tags, data = the expression's field
    names, operators = its operators. None when there is no hypothesis or expression."""
    hyp = (c.hypothesis or "").strip()
    if not description_problems(description_text(hyp)):
        return description_text(hyp)
    idea = re.sub(r"\s+", " ", _TAG.sub(" ", hyp)).strip()
    expr = c.expression or ""
    if not idea and not expr:
        return None
    ops = list(dict.fromkeys(m.lower() for m in _CALL.findall(expr)))
    assigned = set(re.findall(r"(?m)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", expr)) \
        | set(re.findall(r";\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", expr))
    names = [n for n in dict.fromkeys(_NAME.findall(expr))
             if n not in assigned and n.lower() not in ops]
    text = "\n".join((
        f"{DESCRIPTION_LABELS[0]} {idea or 'Cross-sectional signal: ' + expr}",
        f"{DESCRIPTION_LABELS[1]} The alpha reads "
        + (", ".join(names) if names else "the fields in its expression")
        + f" in {c.region} (delay {c.delay}, {c.universe}).",
        f"{DESCRIPTION_LABELS[2]} "
        + (", ".join(ops) if ops else "arithmetic only")
        + f"; neutralization {c.neutralization}, decay {c.decay}.",
    ))
    return text


def shape_problems(candidate: CandidateRecord, spec, datafields=None) -> list[str]:
    """BRAIN's Power Pool shape (``fastexpr.power_pool_shape``) for a Power Pool
    candidate; [] for a regular one."""
    if candidate.track != POWER_POOL:
        return []
    from .fastexpr import power_pool_shape
    return list(power_pool_shape(candidate.expression, spec, datafields=datafields).problems)


def accept_reason(regular_too: bool) -> str:
    return (f"{ACCEPT_PREFIX}: passes BRAIN's Power Pool rules"
            + ("; the regular-alpha checks pass too ([Power Pool + Regular])" if regular_too
               else "; regular-alpha checks relaxed (pure Power Pool: theme quota applies)")
            + ". Submit by hand with the description from `cli power-pool`")


def is_power_pool_accept(decision: DecisionRecord | None) -> bool:
    return (decision is not None and decision.decision == "accept"
            and any(r.startswith(ACCEPT_PREFIX) for r in decision.reasons))


def accept_line(c: CandidateRecord, r: ResultRecord, d: DecisionRecord) -> str:
    stats = ", ".join(f"{k} {v:.2f}" for k, v in (("Sharpe", r.sharpe), ("fitness", r.fitness))
                      if v is not None)
    alpha = brain_alpha_id(r)
    hybrid = any("[Power Pool + Regular]" in x for x in d.reasons)
    return (f"POWER POOL ACCEPT: {c.candidate_id}" + (f" (BRAIN alpha {alpha})" if alpha else "")
            + f", {c.region} {c.universe} D{c.delay}: {stats}"
            + ("; passes the regular checks too" if hybrid else ""))

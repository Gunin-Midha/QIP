"""Fixes after run rs20261130074705 (owner 2026-11-30): evidence credited to the datasets
that carry the signal, new-alpha slots split by new alphas, partner-alone tests capped per
lineage, a temporary server error pauses a model, and robust/sub-universe failures get
neutralization levers. After the IND rescue of the same day: blends keep their base as it
was measured (a flipped base lost Sharpe), a factor neutralization is not blocked by a low
risk-neutralized Sharpe, and a group neutralization the expression already applies is
skipped."""

import dataclasses
import json

import pytest

from alpha_research import arm_designer
from alpha_research import blend_planner as bp
from alpha_research import feasibility
from alpha_research.legs import evidence_datasets, signal_fields
from alpha_research.llm import ChatCompletionsLLMClient, ServerBusy
from alpha_research.repair_agent import RepairAgent, _set_neutralization
from alpha_research.repair_agent import LeverNotApplicable
from alpha_research.research import (SERVER_BUSY_DOWN, BudgetedLLM, CallCounter,
                                     FallbackLLM)
from alpha_research.schemas import DecisionRecord, GateResult, ResultRecord

from test_blend_planner import CFG, GEN, SPEC, meta as bp_meta, outcome, parent_setup, planner

META = {"total_current_assets_4": {"dataset": "fundamental23"},
        "vwap": {"dataset": "pv1"}, "close": {"dataset": "pv1"}, "cap": {"dataset": "pv1"},
        "est_up": {"dataset": "analyst7"}, "pb_rank": {"dataset": "model38"}}

VWAP_TILT = ("gap = (vwap - close) / vwap; pressure = ts_zscore(gap, 21); "
             "quality = group_backfill(total_current_assets_4, industry, 121); "
             "group_rank(pressure, industry) * (0.25 + group_rank(quality, industry))")


# ------------------------------------------------------------------ evidence datasets

def test_a_tilt_factor_is_not_evidence_for_its_dataset(candidate):
    c = candidate(expression=VWAP_TILT, dataset="fundamental23", region="ASI")
    assert signal_fields(VWAP_TILT, SPEC) == {"vwap", "close"}
    assert evidence_datasets(c, SPEC, META) == {"pv1"}


def test_a_blend_is_evidence_for_both_parts_and_a_plain_alpha_for_its_own(candidate):
    blend = candidate(expression="rank(pb_rank) + rank(est_up)", dataset="model38")
    assert evidence_datasets(blend, SPEC, META) == {"model38", "analyst7"}
    plain = candidate(expression="rank(total_current_assets_4)", dataset="fundamental23")
    assert evidence_datasets(plain, SPEC, META) == {"fundamental23"}
    # no catalog facts, or an expression that does not parse: the candidate's label
    assert evidence_datasets(blend, SPEC, {}) == {"model38"}
    assert evidence_datasets(candidate(expression="rank(", dataset="x"), SPEC, META) == {"x"}


def test_arm_designer_scores_and_dead_datasets_follow_the_evidence_datasets(candidate):
    c = candidate(candidate_id="a1", expression=VWAP_TILT, dataset="fundamental23",
                  region="ASI", universe="MINVOL1M", neutralization="INDUSTRY")
    o = {"candidate": c, "result": ResultRecord("a1", "complete", sharpe=3.2),
         "decision": None}
    assert arm_designer.credited(o) == {"fundamental23"}
    o2 = {**o, "datasets": frozenset({"pv1"})}
    cands = {"fundamental23": {"category": "fundamental", "value_score": 1, "alpha_count": 900,
                               "signal_fields": 30},
             "pv1": {"category": "pv", "value_score": 1, "alpha_count": 900,
                     "signal_fields": 30}}
    rows = {r["dataset"]: r for r in arm_designer.score_datasets(
        cands, [o2], "ASI", 1, 1.58, arm_designer.DesignerConfig())}
    assert rows["pv1"]["our_best_sharpe"] == 3.2
    assert rows["fundamental23"]["our_best_sharpe"] is None


# ------------------------------------------------------------------ partner-alone cap

def _alone_plan(candidate, done):
    par, outs = parent_setup(candidate)
    for i, ds in enumerate(done):
        outs.append(outcome(candidate, f"p1_r{i}", ds, 0.6, lever=bp.PARTNER_ALONE,
                            parent="p1", expr=f"rank({ds}_f{i + 1})"))
    cands = bp.partner_candidates(par["candidate"], par["result"], {"prod_correlation"}, outs,
                                  bp_meta(), SPEC, GEN, {}, CFG, 1.58)
    pl, llm = planner([{"index": 0, "keep": True, "reason": "ok"},
                       {"index": 1, "keep": True, "reason": "ok"}])
    plan = pl.plan(par["candidate"], par["decision"], par["result"], {"prod_correlation"},
                   cands, catalog=list(bp_meta()), outcomes=outs, meta=bp_meta(),
                   max_variants=4, metrics={}, tried=[])
    return plan, llm


def test_a_dataset_is_tested_alone_once_per_lineage(candidate):
    plan, _ = _alone_plan(candidate, ["alt"])
    assert [v for v in plan.variants if v.dataset == "alt" and v.weight is None] == []
    assert any("already tested alone in this lineage" in d for d in plan.dropped)


def test_partner_alone_tests_stop_at_the_lineage_cap(candidate):
    plan, _ = _alone_plan(candidate, ["alt", "other"])
    assert all(v.weight is not None for v in plan.variants)
    assert CFG.partner_alone_per_lineage == 2


def test_the_lineage_own_partner_tests_are_seen_as_evidence(candidate):
    par, outs = parent_setup(candidate)
    outs.append(outcome(candidate, "p1_ra", "alt", 1.3, lever=bp.PARTNER_ALONE, parent="p1",
                        expr="rank(alt_f0)"))
    cands = bp.partner_candidates(par["candidate"], par["result"], {"prod_correlation"}, outs,
                                  bp_meta(), SPEC, GEN, {}, CFG, 1.58)
    alt = next(p for p in cands if p.dataset == "alt")
    assert [a["candidate_id"] for a in alt.alone] == ["p1_ra"]


def test_partner_alone_per_lineage_is_configurable():
    assert bp.BlendConfig.from_dict({"partner_alone_per_lineage": 0}).partner_alone_per_lineage == 0
    with pytest.raises(Exception):
        bp.BlendConfig.from_dict({"partner_alone_per_lineage": -1})


# ------------------------------------------------------------------ server busy

def _busy_client(statuses):
    sent = []

    def transport(url, body, headers, timeout):
        sent.append(1)
        st = statuses[min(len(sent), len(statuses)) - 1]
        if st == 200:
            return 200, json.dumps({"choices": [{"message": {"content": "ok"},
                                                 "finish_reason": "stop"}]}).encode()
        return st, json.dumps({"error": {"message": "high demand"}}).encode()

    return ChatCompletionsLLMClient("groq:qwen/qwen3.8-27b", api_key="k", transport=transport,
                                    sleep=lambda s: None), sent


def test_a_server_error_after_the_retries_pauses_the_model_then_downs_it():
    now = [0.0]
    counter = CallCounter(None, clock=lambda: now[0])
    client, sent = _busy_client([503])
    m = BudgetedLLM(client, counter=counter)
    with pytest.raises(ServerBusy):
        m.complete("s", "u")
    assert len(sent) == 4                       # first try + 3 retries
    assert m.model not in counter.down and not counter.is_up(m.model)
    for _ in range(SERVER_BUSY_DOWN - 1):
        now[0] += 10_000
        with pytest.raises(Exception):
            m.complete("s", "u")
    assert m.model in counter.down              # several pauses in a row: out for the run


def test_a_success_resets_the_server_busy_streak():
    now = [0.0]
    counter = CallCounter(None, clock=lambda: now[0])
    client, _ = _busy_client([503, 503, 503, 503, 200])
    m = BudgetedLLM(client, counter=counter)
    with pytest.raises(ServerBusy):
        m.complete("s", "u")
    now[0] += 10_000
    assert m.complete("s", "u") == "ok" and counter.busy_streak[m.model] == 0


# ------------------------------------------------------------------ IND robust-universe fix

def test_set_neutralization_takes_the_first_finer_target(candidate):
    c = candidate(neutralization="NONE", region="IND", universe="TOP500")
    step = {"to": ["SECTOR", "INDUSTRY", "SUBINDUSTRY"]}
    assert _set_neutralization(c, step, SPEC).neutralization == "SECTOR"
    c2 = dataclasses.replace(c, neutralization="SECTOR")
    assert _set_neutralization(c2, step, SPEC).neutralization == "INDUSTRY"
    with pytest.raises(LeverNotApplicable):
        _set_neutralization(dataclasses.replace(c, neutralization="SUBINDUSTRY"), step, SPEC)


def _robust_fail(rn):
    d = DecisionRecord("p", "repair", "sub_universe", gate_results=[
        GateResult("brain:LOW_ROBUST_UNIVERSE_SHARPE", False, 0.77, 1.0, ""),
        GateResult("sharpe", True, 2.24, 1.58, "")])
    r = ResultRecord("p", "complete", sharpe=2.24, sub_universe_sharpe=1.19,
                     check_values={"LOW_SHARPE": {"value": 2.24, "limit": 1.58},
                                   "LOW_SUB_UNIVERSE_SHARPE": {"value": 1.19, "limit": 0.66}},
                     alt_stats={"risk_neutralized": {"sharpe": rn}} if rn is not None else {})
    return d, r


def test_factor_neutralization_is_not_blocked_by_a_low_risk_neutralized_sharpe():
    # IND rescue 2026-11-30: risk-neutralized 1.21 (< 0.9 x 1.58), yet STATISTICAL kept
    # Sharpe 2.24 and raised robust-universe 0.77 -> 0.92, the best of six variants
    cfg = feasibility.FeasibilityConfig(enabled=True)
    for rn in (1.21, 1.6, None):
        d, r = _robust_fail(rn)
        assert feasibility.blocked("neutralize_statistical", mechanical=True, decision=d,
                                   result=r, failing={"sub_universe"}, sign_first=False,
                                   config=cfg) is None


IND_R2B = ("disp = winsorize(ts_backfill(anl4_eps_high - anl4_eps_low, 5), std=4); "
           "blend_a = -group_rank(group_neutralize(ts_decay_linear(disp, 10), sector), sector); "
           "blend_b = group_rank(est_up - est_dn, sector); "
           "blend_bf = if_else(is_nan(blend_b), 0.5, blend_b); blend_a + 2 * blend_bf")


def test_a_group_the_expression_already_applies_is_skipped(candidate):
    from alpha_research.legs import already_grouped
    assert already_grouped(IND_R2B, "SECTOR", SPEC)
    assert not already_grouped(IND_R2B, "INDUSTRY", SPEC)
    assert not already_grouped(IND_R2B.replace("blend_a + 2 * blend_bf",
                                               "(blend_a + blend_bf) * rank(adv20)"),
                               "SECTOR", SPEC)                     # a tilt un-centres it
    assert not already_grouped("rank(close) + group_rank(open, sector)", "SECTOR", SPEC)
    c = candidate(neutralization="NONE", region="IND", universe="TOP500", expression=IND_R2B)
    step = {"to": ["SECTOR", "INDUSTRY", "SUBINDUSTRY"]}
    assert _set_neutralization(c, step, SPEC).neutralization == "INDUSTRY"
    with pytest.raises(LeverNotApplicable, match="change nothing"):
        _set_neutralization(c, {"to": "SECTOR"}, SPEC)


def test_the_playbook_offers_neutralizations_for_sub_universe(playbook):
    names = [lv.name for lv in playbook.entries["sub_universe"]]
    assert {"set_neutralization", "neutralize_slow_and_fast",
            "neutralize_statistical"} <= set(names)


def test_blend_levers_keep_the_base_as_measured():
    # IND rescue 2026-11-30: flipping the base measured at Sharpe -1.05 cut the blend's
    # Sharpe 2.24 -> 1.65 (SECTOR) / 1.18 (NONE); a negative part can hedge inside a blend
    assert not hasattr(RepairAgent, "_oriented")


# ------------------------------------------------------------------ combine fixes

def _robust(cid, value, sharpe=2.24):
    d = DecisionRecord(cid, "repair", "sub_universe", gate_results=[
        GateResult("brain:LOW_ROBUST_UNIVERSE_SHARPE", False, value, 1.0, ""),
        GateResult("sharpe", True, sharpe, 1.58, "")])
    r = ResultRecord(cid, "complete", sharpe=sharpe,
                     check_values={"LOW_ROBUST_UNIVERSE_SHARPE": {"value": value, "limit": 1.0}})
    return d, r


def test_two_improving_fixes_of_one_parent_are_combined(memory, playbook, candidate):
    # IND 2026-11-30: STATISTICAL 0.77 -> 0.92, breadth x2 0.77 -> 0.96, both 1.06 (passed)
    from alpha_research.repair_agent import COMBINE_LEVER, RepairOutcome
    base = dict(region="IND", universe="TOP500", neutralization="NONE", dataset="analyst4")
    p = candidate(candidate_id="p", expression="rank(close) + rank(open)", **base)
    stat = candidate(candidate_id="p_r1a", parent_id="p", lever="neutralize_statistical",
                     generation=1, **{**base, "neutralization": "STATISTICAL"},
                     expression=p.expression)
    blend = candidate(candidate_id="p_r1b", parent_id="p", lever="breadth_blend", generation=1,
                      expression="rank(close) + 2 * rank(open)", **base)
    worse = candidate(candidate_id="p_r1c", parent_id="p", lever="increase_decay",
                      generation=1, expression=p.expression, **{**base, "decay": 12})
    for c, v in ((p, 0.77), (stat, 0.92), (blend, 0.96), (worse, 0.60)):
        d, r = _robust(c.candidate_id, v)
        memory.put_candidate(c), memory.put_result(r), memory.put_decision(d)
    agent = RepairAgent(playbook, SPEC, memory)
    outcomes = memory.candidate_outcomes()
    for start, want_expr in ((blend, blend.expression), (stat, blend.expression)):
        out = RepairOutcome(start.candidate_id)
        kids = agent._combined(start, outcomes, 4, out)
        assert len(kids) == 1, out.notes                  # never the sibling that got worse
        k = kids[0]
        assert (k.expression, k.neutralization) == (want_expr, "STATISTICAL")
        assert k.lever == COMBINE_LEVER and k.parent_id == start.candidate_id
    # an alpha that did not get closer than its parent combines nothing
    assert agent._combined(worse, outcomes, 4, RepairOutcome("w")) == []

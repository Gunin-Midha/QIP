"""WARNING checks beyond their limit, concentration in the distance and the feasibility rule,
breadth partners from a dataset the alpha reads another field of (2026-11-28, owner: general
fix after AMR lead r01a140_001: Sharpe 1.31, CONCENTRATED_WEIGHT 0.61-0.97 vs 0.10 in every
child; the base's concentration came back WARNING and was never routed, a failed
CONCENTRATED_WEIGHT counted 0 in the distance, the Sharpe-gap rule left out every
concentration lever, and analyst69 breadth was never offered because the alpha read one
analyst69 level field)."""

import dataclasses

import pytest

from alpha_research import breadth as b
from alpha_research import feasibility
from alpha_research.config import ConfigError, load_config
from alpha_research.evaluator import evaluate, run_gates, warnings_beyond_limit
from alpha_research.feasibility import FeasibilityConfig
from alpha_research.lever_stats import distance, failing_classes
from alpha_research.repair_agent import RepairOutcome
from alpha_research.schemas import DecisionRecord, GateResult, ResultRecord

from conftest import ROOT
from test_breadth import CFG, agent, lead

SIDES = {"CONCENTRATED_WEIGHT": "above", "IS_LADDER_SHARPE": "below", "LOW_SHARPE": "below"}
NOTES = [
    "brain_check_not_counted: LOW_SHARPE='WARNING' value 1.31 limit 1.58",
    "brain_check_not_counted: CONCENTRATED_WEIGHT='WARNING' value 0.605989 limit 0.1",
    "brain_check_not_counted: IS_LADDER_SHARPE='WARNING' value 1.35 limit 1.58",
    "brain_check_not_counted: CLUSTER_TEST='WARNING' value 1.25 limit 1.58",
    "brain_check_not_counted: MATCHES_THEMES='WARNING'",
    "brain_check_not_counted: SELF_CORRELATION='PENDING'",
]


def amr_result(cid="p", notes=NOTES, checks=None, **kw):
    cv = {"LOW_SHARPE": {"value": 1.31, "limit": 1.58},
          "CONCENTRATED_WEIGHT": {"value": 0.605989, "limit": 0.1},
          "IS_LADDER_SHARPE": {"value": 1.35, "limit": 1.58}}
    return ResultRecord(cid, "complete", sharpe=kw.pop("sharpe", 1.31), fitness=1.11,
                        turnover=0.115, sub_universe_sharpe=0.74, sub_universe_cutoff=0.69,
                        checks=checks if checks is not None else {"LOW_FITNESS": True},
                        check_values=cv, notes=list(notes), **kw)


def test_warnings_beyond_limit_reads_value_limit_and_side():
    got = warnings_beyond_limit(amr_result(), SIDES.items())
    assert got == {"LOW_SHARPE": (1.31, 1.58), "CONCENTRATED_WEIGHT": (0.605989, 0.1),
                   "IS_LADDER_SHARPE": (1.35, 1.58)}
    # within the limit, or a check not listed (CLUSTER_TEST), is not counted
    inside = ["brain_check_not_counted: CONCENTRATED_WEIGHT='WARNING' value 0.05 limit 0.1"]
    assert warnings_beyond_limit(amr_result(notes=inside), SIDES.items()) == {}
    assert warnings_beyond_limit(amr_result(), ()) == {}


def test_a_warning_beyond_its_limit_is_a_failed_brain_gate(make_config, playbook):
    config = make_config(gates__use_brain_checks=True, gates__warning_beyond_limit=SIDES,
                         gates__submission_checks=["MATCHES_THEMES"])
    gates = {g.name: g for g in run_gates(amr_result(), config)}
    cw = gates["brain:CONCENTRATED_WEIGHT"]
    assert cw.passed is False and (cw.value, cw.threshold) == (0.605989, 0.1)
    assert "WARNING beyond its limit" in cw.note
    assert gates["brain:IS_LADDER_SHARPE"].passed is False
    assert "brain:CLUSTER_TEST" not in gates
    d = evaluate(amr_result(), config, playbook)
    assert {"sharpe", "concentration", "recent_sharpe"} <= failing_classes(d, amr_result())
    # BRAIN's own PASS/FAIL wins over the note; off when not configured
    ok = {g.name: g for g in run_gates(amr_result(checks={"CONCENTRATED_WEIGHT": True}), config)}
    assert ok["brain:CONCENTRATED_WEIGHT"].passed is True
    plain = make_config(gates__use_brain_checks=True)
    assert "brain:CONCENTRATED_WEIGHT" not in {g.name for g in run_gates(amr_result(), plain)}


def test_config_warning_sides(make_config):
    with pytest.raises(ConfigError):
        make_config(gates__warning_beyond_limit={"CONCENTRATED_WEIGHT": "over"})
    real = load_config(ROOT / "config" / "thresholds.yaml")
    sides = dict(real.gates.warning_beyond_limit)
    assert sides["CONCENTRATED_WEIGHT"] == "above" and sides["LOW_2Y_SHARPE"] == "below"
    assert "CLUSTER_TEST" not in sides
    assert not set(sides) & set(real.gates.submission_checks)


def test_a_failed_concentration_counts_in_the_distance_as_unmeasured():
    r = amr_result()
    d = DecisionRecord("p", "repair", "concentration", gate_results=[
        GateResult("brain:CONCENTRATED_WEIGHT", False, 0.86, 0.1, "")])
    # was 0 (scored higher-is-better); unit unknown (OQ-2), so the unmeasured penalty
    assert distance(d, r) == pytest.approx(0.5)
    assert distance(d, r, unmeasured_penalty=0.3) == pytest.approx(0.3)


FAR = FeasibilityConfig(enabled=True)


def test_far_concentration_keeps_its_levers_despite_the_sharpe_gap():
    d = DecisionRecord("p", "repair", "sharpe", gate_results=[
        GateResult("sharpe", False, 1.31, 1.58, ""),
        GateResult("brain:CONCENTRATED_WEIGHT", False, 0.606, 0.1, "")])
    r = amr_result()                                       # Sharpe needs x1.21

    def why(name, failing, config=FAR):
        return feasibility.blocked(name, mechanical=True, decision=d, result=r,
                                   failing=failing, sign_first=False, config=config)
    assert why("swap_sibling_field", {"sharpe", "concentration"}) is None
    assert why("combo:backfill_fields+winsorize", {"sharpe", "concentration"}) is None
    # other mechanical levers still out; and without the concentration failure, all out
    assert "never raised Sharpe" in why("increase_decay", {"sharpe", "concentration"})
    assert "never raised Sharpe" in why("swap_sibling_field", {"sharpe"})
    assert "never raised Sharpe" in why("tighten_truncation", {"sharpe", "concentration"})
    # concentration only 2x the limit, or the rule off: out
    near = amr_result()
    near.check_values["CONCENTRATED_WEIGHT"] = {"value": 0.2, "limit": 0.1}
    assert not feasibility.concentration_far(near, {"concentration"}, FAR)
    off = FeasibilityConfig(enabled=True, concentration_far_ratio=0)
    assert "never raised Sharpe" in why("swap_sibling_field", {"sharpe", "concentration"}, off)
    with pytest.raises(ConfigError):
        FeasibilityConfig.from_dict({"concentration_levers": "tighten_truncation"})


def test_breadth_from_a_dataset_the_alpha_reads_a_level_field_of(memory, playbook, candidate):
    # the lead reads a non-revision field of "anl" (like the analyst69 EPS level): anl's
    # breadth is still offered; once it reads an anl revision family, anl is its own
    c, r, d = lead(candidate, expr="rank(own_f0) + rank(anl_market_status)")
    a = agent(memory, playbook, [(c, r, d)])
    kids = a._breadth_blends(c, d, r, memory.candidate_outcomes(), 4, RepairOutcome("p1"))
    assert kids and all("[breadth partner=anl " in k.hypothesis for k in kids)
    c2, r2, d2 = lead(candidate, cid="p2",
                      expr="rank(own_f0) + rank(anl_best_eps_4wk_up - anl_best_eps_4wk_dn)")
    a2 = agent(memory, playbook, [(c2, r2, d2)])
    kids2 = a2._breadth_blends(c2, d2, r2, memory.candidate_outcomes(), 4, RepairOutcome("p2"))
    assert all("partner=anl " not in k.hypothesis for k in kids2)
    assert b.BREADTH_LEVER and CFG.enabled


# ---------------------------------------------------------------- swap_sibling_field
from alpha_research import siblings as sib                          # noqa: E402
from alpha_research.fastexpr import FastExprSpec                    # noqa: E402
from alpha_research.lever_stats import RepairLearningConfig         # noqa: E402
from alpha_research.repair import Playbook                          # noqa: E402
from alpha_research.repair_agent import RepairAgent, _mechanical, lever_kind   # noqa: E402

from conftest import PLAYBOOK                                      # noqa: E402

SPEC = FastExprSpec.load(ROOT / "config" / "fastexpr.yaml")
M39 = {f: {"dataset": "model39", "category": "model", "type": "MATRIX", "coverage": 1.0,
           "alpha_count": n, "description": "x"}
       for f, n in (("sector_vm_rank", 943), ("sector_vm_rank_float", 933),
                    ("sector_vm_rank_float_3", 193), ("global_vm_rank_float_3", 209))}
M39["anl_eps"] = {"dataset": "analyst69", "category": "analyst", "type": "MATRIX",
                  "coverage": 0.5, "alpha_count": 47, "description": "x"}
BASE_EXPR = ("v = ts_av_diff(sector_vm_rank_float_3, 63); "
             "group_rank(rank(v) + 0.5 * rank(anl_eps), country)")


def test_siblings_share_a_stem_within_a_dataset():
    assert sib.stem("sector_vm_rank_float_3") == "sector_vm_rank" == sib.stem("sector_vm_rank")
    assert sib.siblings("sector_vm_rank_float_3", M39) == ["sector_vm_rank",
                                                           "sector_vm_rank_float"]
    assert sib.siblings("anl_eps", M39) == []
    assert sib.stem("mdl_2", ()) == "mdl_2"                  # at least two parts are kept


def _amr(cid, expr, cw, region="AMR", parent=None, **kw):
    from datetime import date
    from alpha_research.schemas import CandidateRecord
    c = CandidateRecord(candidate_id=cid, expression=expr, region=region, universe="TOP600",
                        delay=1, decay=6, neutralization="COUNTRY", truncation=0.08,
                        start_date=date(2014, 1, 1), end_date=date(2023, 12, 31), dataset="model39",
                        parent_id=parent, generation=0 if parent is None else 1)
    notes = []
    checks = {}
    if cw == "warn":
        notes = ["brain_check_not_counted: CONCENTRATED_WEIGHT='WARNING' value 0.61 limit 0.1"]
    elif cw is not None:
        checks = {"CONCENTRATED_WEIGHT": cw}
    r = ResultRecord(cid, "complete", sharpe=kw.get("sharpe", 1.31), fitness=1.11,
                     turnover=0.12, checks=checks, notes=notes,
                     check_values={"LOW_SHARPE": {"value": kw.get("sharpe", 1.31),
                                                  "limit": 1.58},
                                   "CONCENTRATED_WEIGHT": {"value": 0.61, "limit": 0.1}})
    d = DecisionRecord(cid, "repair", "sharpe", gate_results=[
        GateResult("sharpe", False, r.sharpe, 1.58, ""),
        GateResult("brain:CONCENTRATED_WEIGHT", False, 0.61, 0.1, "")])
    return c, r, d


def _store(memory, rows):
    for c, r, d in rows:
        memory.put_candidate(c)
        memory.put_result(r)
        memory.put_decision(d)


def test_records_and_choice_follow_the_market_evidence(memory):
    rows = [_amr("a1", BASE_EXPR, "warn"),
            _amr("a2", "rank(sector_vm_rank_float_3)", False),
            _amr("a3", "rank(sector_vm_rank_float)", True),
            _amr("a4", "rank(sector_vm_rank)", True),
            _amr("a5", "rank(sector_vm_rank)", True),
            _amr("u1", "rank(sector_vm_rank_float)", False, region="USA")]   # other market
    _store(memory, rows)
    recs = sib.records(memory.candidate_outcomes(), "AMR", 1, SPEC)
    assert recs["sector_vm_rank_float_3"] == sib.Record(2, 0)
    assert recs["sector_vm_rank_float"] == sib.Record(0, 1)
    assert recs["anl_eps"] == sib.Record(1, 0)                # no sibling: never swapped
    field, s, why = sib.choose({"sector_vm_rank_float_3", "anl_eps"}, M39, recs)
    # best record first (2 passes), not the least used
    assert (field, s) == ("sector_vm_rank_float_3", "sector_vm_rank") and "2 of 2" in why
    # a field that passes as often as it fails is left alone
    assert sib.choose({"sector_vm_rank_float"}, M39, recs) is None
    assert sib.choose({"sector_vm_rank_float_3"}, M39, recs, min_fails=3) is None


def test_repair_wave_swaps_the_field_despite_the_sharpe_gap(memory):
    rows = [_amr("p1", BASE_EXPR, "warn"), _amr("a2", "rank(sector_vm_rank_float_3)", False),
            _amr("a3", "rank(sector_vm_rank_float)", True)]
    _store(memory, rows)
    learning = dataclasses.replace(RepairLearningConfig(), max_depth=4, max_trials_per_root=20,
                                   patience=10, feasibility=FeasibilityConfig(enabled=True))
    agent = RepairAgent(Playbook.load(PLAYBOOK), SPEC, memory, field_meta={("AMR", 1): M39},
                        learning=learning)
    c, r, d = rows[0]
    wave = agent.repair_wave(c, d, r, size=4)
    kids = [k for k in wave.children if k.lever == sib.SIBLING_LEVER]
    assert len(kids) == 1, wave.notes
    assert "sector_vm_rank_float_3" not in kids[0].expression
    assert "ts_av_diff(sector_vm_rank_float, 63)" in kids[0].expression
    assert any("sector_vm_rank_float_3 -> sector_vm_rank_float" in n for n in wave.notes)
    # truncation is no longer offered for concentration
    assert not any(k.lever == "tighten_truncation" for k in wave.children)
    assert _mechanical(sib.SIBLING_LEVER) and lever_kind(sib.SIBLING_LEVER) == "data"


def test_a_bare_trailing_digit_is_a_different_signal_not_a_sibling():
    meta = {f: {"dataset": "option8"} for f in ("implied_volatility_mean_skew_60",
                                                "implied_volatility_mean_skew_20")}
    meta.update({f: {"dataset": "fnd93"} for f in ("fnd93_tax_accruals_12",
                                                   "fnd93_tax_accruals_22")})
    assert sib.siblings("implied_volatility_mean_skew_60", meta) == []
    assert sib.siblings("fnd93_tax_accruals_12", meta) == []
    assert sib.stem("pv70_ibeseps_score_float") == "pv70_ibeseps_score"


def test_a_field_that_fails_only_with_partners_is_not_swapped(memory):
    # IND 2026-11-28: alphas reading ..._float with analyst partners failed the check, the
    # field alone never did; swapping it gave identical numbers
    rows = [_amr("b1", BASE_EXPR, False),
            _amr("b2", "rank(sector_vm_rank_float_3) + rank(anl_eps)", False),
            _amr("b3", "ts_mean(sector_vm_rank_float_3, 5) * rank(close)", True),
            _amr("b4", "rank(sector_vm_rank)", True)]
    _store(memory, rows)
    outs = memory.candidate_outcomes()
    recs = sib.records(outs, "AMR", 1, SPEC)
    alone = sib.records(outs, "AMR", 1, SPEC, alone=True)
    assert recs["sector_vm_rank_float_3"] == sib.Record(2, 1)
    assert alone["sector_vm_rank_float_3"] == sib.Record(0, 1)     # base field aside
    assert "anl_eps" not in alone
    assert sib.choose({"sector_vm_rank_float_3"}, M39, recs) is not None   # old rule
    assert sib.choose({"sector_vm_rank_float_3"}, M39, recs, alone=alone) is None

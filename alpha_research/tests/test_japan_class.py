"""ASI Japan robustness as its own repair class (owner 2026-12-03, after theme run
rs20261203055645): BRAIN's LOW_ASI_JPN_SHARPE -> class ``japan``; levers that lowered it in
memory are left out; drop_weak_legs drops the part that fails Japan alone."""

import dataclasses

import pytest

from alpha_research import feasibility, legs
from alpha_research.evaluator import FAILURE_PRIORITY, check_class
from alpha_research.fastexpr import analyze
from alpha_research.feasibility import FeasibilityConfig
from alpha_research.repair import Lever, Playbook
from alpha_research.repair_agent import LeverNotApplicable, RepairOutcome
from alpha_research.schemas import FAILURE_CLASSES, DecisionRecord, GateResult, ResultRecord

from conftest import PLAYBOOK
from test_feasibility import BASE, ON, agent, store
from test_rescue_lessons import SPEC

JPN = "LOW_ASI_JPN_SHARPE"


def result(cid, sharpe, japan=None):
    cv = {"LOW_SHARPE": {"value": sharpe, "limit": 1.0}}
    if japan is not None:
        cv[JPN] = {"value": japan, "limit": 1.0}
    return ResultRecord(cid, "complete", sharpe=sharpe, fitness=1.0, turnover=0.2,
                        check_values=cv)


def japan_decision(cid, japan):
    return DecisionRecord(cid, "repair", "japan", gate_results=[
        GateResult("sharpe", True, 2.87, 1.0, ""),
        GateResult(f"brain:{JPN}", False, japan, 1.0, "")])


def test_the_japan_check_has_its_own_class():
    assert check_class(f"brain:{JPN}") == "japan"
    assert "japan" in FAILURE_CLASSES
    order = list(FAILURE_PRIORITY)
    assert order.index("investability") < order.index("japan") < order.index("sub_universe")
    # the other region-part checks are unchanged
    assert check_class("brain:LOW_GLB_AMER_SHARPE") == "sub_universe"


def test_playbook_tries_the_failing_part_first_and_never_tilts_to_liquid_names():
    names = [lv.name for lv in Playbook.load(PLAYBOOK).entries["japan"]]
    assert names[0] == legs.DROP_LEVER and "change_universe" in names
    assert not {"liquidity_tilt", "hump", "restrict_to_liquid_fields"} & set(names)


@pytest.mark.parametrize("lever", ["liquidity_tilt", "hump", "restrict_to_liquid_fields",
                                   "breadth_blend", "combo:liquidity_tilt+increase_decay"])
def test_levers_that_lowered_japan_are_left_out(lever):
    d, r = japan_decision("p", 0.38), result("p", 2.87, japan=0.38)
    why = feasibility.blocked(lever, mechanical=True, decision=d, result=r,
                              failing={"japan"}, sign_first=False, config=ON)
    assert why and "Japan" in why
    # not for this reason when Japan passes
    other = feasibility.blocked(lever, mechanical=True, decision=d, result=r,
                                failing={"sharpe"}, sign_first=False, config=ON)
    assert other is None or "Japan" not in other


def test_change_universe_and_neutralizations_stay():
    d, r = japan_decision("p", 0.38), result("p", 2.87, japan=0.38)
    for lever in ("change_universe", "neutralize_slow", "lengthen_ts_window"):
        assert feasibility.blocked(lever, mechanical=True, decision=d, result=r,
                                   failing={"japan"}, sign_first=False, config=ON) is None


def test_the_harmful_list_is_configurable():
    cfg = FeasibilityConfig.from_dict({"enabled": True, "japan_harmful_levers": []})
    d, r = japan_decision("p", 0.38), result("p", 2.87, japan=0.38)
    assert feasibility.blocked("liquidity_tilt", mechanical=True, decision=d, result=r,
                               failing={"japan"}, sign_first=False, config=cfg) is None


def test_part_weakness_by_a_brain_check():
    rows = [{"part": "eps", "result": result("a", 1.70, japan=-0.08)},
            {"part": "rev", "result": result("b", 2.26, japan=1.02)}]
    weak, why = legs.part_weakness(rows, sub_mode=False, limit_share=None, whole_sharpe=None,
                                   config=ON, check=JPN)
    assert weak == [0] and JPN in why
    # no part passes alone: nothing to drop on this check
    rows[1] = {"part": "rev", "result": result("b", 2.26, japan=0.9)}
    assert legs.part_weakness(rows, sub_mode=False, limit_share=None, whole_sharpe=None,
                              config=ON, check=JPN)[0] == []


def asi_lineage(memory, candidate, japans=(-0.08, 1.02)):
    """An ASI alpha of two parts (Sharpe 2.87, Japan 0.38), each part measured alone."""
    base = candidate(candidate_id="j", expression=BASE, region="ASI", universe="MINVOL1M",
                     dataset="news1", neutralization="SLOW")
    d, r = japan_decision("j", 0.38), result("j", 2.87, japan=0.38)
    store(memory, base, r, d)
    for i, (leg, jp) in enumerate(zip(legs.split_legs(BASE, SPEC), japans)):
        c = dataclasses.replace(base, candidate_id=f"j_r1{'cd'[i]}", expression=leg,
                                parent_id="j", generation=1, lever=legs.LEG_LEVER)
        store(memory, c, result(c.candidate_id, 1.7 + i, japan=jp))
    return base, d, r


def test_drop_weak_legs_keeps_the_part_that_holds_in_japan(memory, candidate):
    base, d, r = asi_lineage(memory, candidate)
    child = agent(memory)._apply(base, Lever(legs.DROP_LEVER), d, r, None, [],
                                 RepairOutcome("x"))
    assert "news_pos" not in child.expression and "val_score" in child.expression
    assert JPN in child.hypothesis and analyze(child.expression, SPEC).ok


def test_drop_weak_legs_without_a_passing_part_is_not_applicable(memory, candidate):
    base, d, r = asi_lineage(memory, candidate, japans=(-0.08, 0.5))
    with pytest.raises(LeverNotApplicable):
        agent(memory)._apply(base, Lever(legs.DROP_LEVER), d, r, None, [],
                             RepairOutcome("x"))


def test_a_japan_wave_tries_the_failing_part_first(memory, candidate):
    base, d, r = asi_lineage(memory, candidate)
    out = agent(memory).repair_wave(base, d, r, size=4)
    order = next(n for n in out.notes if n.startswith("wave order:"))
    assert order.split(": ", 1)[1].startswith(legs.DROP_LEVER)
    # two parts: the kept part is the one already measured alone, so no new simulation;
    # the lineage goes on from that measured part
    assert any("dropped part(s) 1 of 2" in n for n in out.notes)
    assert any("already in memory" in n for n in out.notes)
    levers = [c.lever for c in out.children]
    assert "change_universe" in levers
    assert not {"liquidity_tilt", "hump", "restrict_to_liquid_fields"} & set(levers)

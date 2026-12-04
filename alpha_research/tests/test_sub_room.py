"""Sub-universe with Sharpe to spare (2026-12-01, EUR lineage r03a265_001): when only
sub-universe fails and the full Sharpe is >= 1.3 x bar, blends are left out (BRAIN's limit
is a share of the alpha's own Sharpe, so a partner raises both), the size tilt goes on the
blend's base part only (tilt_base_part), and the base's parts are tested alone."""
import dataclasses
from datetime import date

import pytest

from alpha_research import feasibility, legs
from alpha_research.repair_agent import MECHANICAL, LeverNotApplicable, RepairAgent, build_blend
from alpha_research.schemas import CandidateRecord

from test_feasibility import (BASE, ON, PARTNER, agent, blocked, result, sharpe_decision,
                              store, sub_decision)
from test_rescue_lessons import SPEC


def cand(cid, expr, parent=None, lever=None, gen=0):
    return CandidateRecord(candidate_id=cid, expression=expr, region="EUR",
                           universe="TOP2500", delay=1, decay=5,
                           neutralization="STATISTICAL", truncation=0.08,
                           start_date=date(2014, 1, 1), end_date=date(2023, 12, 31),
                           dataset="model38", parent_id=parent, lever=lever, generation=gen)


def test_blends_are_out_when_only_sub_universe_fails_with_sharpe_to_spare():
    d, r = sub_decision("p", 1.11, 1.55), result("p", 2.99, sub=1.11, cutoff=1.55)
    for name in ("breadth_blend", "recipe_blend", "blend_plan", "blend_other_dataset"):
        assert "rises with Sharpe" in blocked(name, False, d, r, {"sub_universe"})
    assert blocked("tilt_base_part", True, d, r, {"sub_universe"}) is None
    # another failing class, or Sharpe without room: blends stay
    assert blocked("breadth_blend", False, d, r, {"sub_universe", "fitness"}) is None
    low = result("p", 1.9, sub=0.9, cutoff=0.99)                  # 1.9 < 1.3 x 1.58
    assert blocked("breadth_blend", False, sub_decision("p", 0.9, 0.99), low,
                   {"sub_universe"}) is None
    off = dataclasses.replace(ON, sub_room_sharpe_share=0)
    assert not feasibility.sub_room(r, {"sub_universe"}, 1.58, off)


def test_tilt_base_part_tilts_only_the_base():
    blend = build_blend(BASE, PARTNER, SPEC)
    c = cand("b", blend)
    out = MECHANICAL["tilt_base_part"](c, {"field": "cap", "offset": 0.25}, SPEC)
    assert out.expression.endswith("blend_a * (0.25 + rank(cap)) + blend_bf")
    with pytest.raises(LeverNotApplicable, match="already tilted"):
        MECHANICAL["tilt_base_part"](out, {"field": "cap", "offset": 0.25}, SPEC)
    with pytest.raises(LeverNotApplicable, match="not a blend"):
        MECHANICAL["tilt_base_part"](cand("n", BASE), {}, SPEC)
    # a blend tilted as a whole keeps that tilt outside
    whole = MECHANICAL["size_tilt"](c, {"field": "adv20", "offset": 0.25}, SPEC)
    both = MECHANICAL["tilt_base_part"](whole, {"field": "cap", "offset": 0.25}, SPEC)
    assert both.expression.endswith(
        "(blend_a * (0.25 + rank(cap)) + blend_bf) * (0.25 + rank(adv20))")


def test_parts_are_found_through_zscore_and_smoothing():
    e = ("vol_rank = group_rank(-ts_std_dev(returns, 20), industry); "
         "fund_rank = group_rank(-val_score, industry); combined_z = zscore(vol_rank + fund_rank); "
         "ts_decay_linear(combined_z, 5)")
    assert legs.split_legs(e, SPEC) == [
        "ts_decay_linear(zscore(group_rank(-ts_std_dev(returns, 20), industry)), 5)",
        "ts_decay_linear(zscore(group_rank(-val_score, industry)), 5)"]
    # a single term under wrappers is no split
    assert legs.split_legs("ts_decay_linear(zscore(rank(val_score)), 5)", SPEC) == []


def test_wave_tests_the_base_parts_and_tilts_the_base_instead_of_blending(memory):
    base_expr = ("vol_rank = group_rank(-ts_std_dev(returns, 20), industry); "
                 "fund_rank = group_rank(-val_score, industry); "
                 "ts_decay_linear(zscore(vol_rank + fund_rank), 5)")
    root = cand("root", base_expr)
    store(memory, root, result("root", 1.82, sub=0.55, cutoff=0.95),
          sub_decision("root", 0.55, 0.95))
    lead = cand("root_r1a", build_blend(base_expr, PARTNER, SPEC), parent="root",
                lever="breadth_blend", gen=1)
    r, d = result("root_r1a", 2.99, sub=1.11, cutoff=1.55), sub_decision("root_r1a", 1.11, 1.55)
    store(memory, lead, r, d)
    ra = agent(memory)
    rep = ra.repair_wave(lead, d, r, size=4)
    levers = [c.lever for c in rep.children]
    assert "tilt_base_part" in levers
    assert not set(levers) & feasibility.BLEND_LEVERS
    tests = [c for c in rep.children if c.lever == legs.LEG_LEVER]
    assert {c.expression for c in tests} == set(legs.split_legs(base_expr, SPEC))
    assert all(c.parent_id == "root_r1a" for c in tests)
    assert any("sub-universe only, Sharpe to spare" in n for n in rep.notes)

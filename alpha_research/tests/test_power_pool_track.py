"""Power Pool alphas made on purpose (owner 2026-12-02): theme runs whose alphas carry
track "power_pool", are judged by thresholds.yaml power_pool, fit BRAIN's shape before
BRAIN and carry their submission description."""

import json
from dataclasses import replace

import pytest

from alpha_research import power_pool
from alpha_research.config import ConfigError, load_config
from alpha_research.evaluator import evaluate
from alpha_research.fastexpr import FastExprSpec
from alpha_research.generator import AlphaGenerator, GenerationSettings, Source, load_generator_config
from alpha_research.llm import ScriptedLLMClient
from alpha_research.pipeline import Pipeline
from alpha_research.prompts import repair_user
from alpha_research.repair import Lever
from alpha_research.repair_agent import RepairAgent, RepairOutcome
from alpha_research.research import ResearchRun, load_plan, load_seeds, load_theme
from alpha_research.schemas import CandidateRecord, DecisionRecord, ResultRecord, experiment_hash

from conftest import MAIN_CONFIG, ROOT

SPEC = FastExprSpec.load(ROOT / "config" / "fastexpr.yaml")
DESC = ("Idea: firms whose operating profit improves against their own year are re-rated. "
        "Rationale for data used: ebit and assets share a currency, so the ratio compares "
        "markets fairly. Rationale for operators used: a yearly z-score, its yearly change, "
        "ranked within country.")
GOOD = "group_rank(ts_delta(ts_zscore(ebit / assets, 252), 252), country)"
BIG = "rank(a + b + c + d)"   # four data fields


def cand(**kw):
    base = dict(candidate_id="pp1", expression=GOOD, region="ASI", universe="MINVOL1M",
                delay=1, decay=4, neutralization="INDUSTRY", truncation=0.08,
                start_date="2014-01-01", end_date="2023-12-31", max_trade="ON",
                track="power_pool", hypothesis=DESC, dataset="fundamental23")
    base.update(kw)
    return CandidateRecord.from_dict(base)


def result(**kw):
    """A Power Pool alpha as BRAIN reports it: fails the regular Sharpe/fitness bars."""
    checks = {"LOW_SHARPE": False, "LOW_FITNESS": False, "LOW_TURNOVER": True,
              "HIGH_TURNOVER": True, "LOW_SUB_UNIVERSE_SHARPE": True,
              "LOW_ASI_JPN_SHARPE": True, "LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO": True,
              "CONCENTRATED_WEIGHT": True, "LOW_2Y_SHARPE": False,
              "SELF_CORRELATION": True, "PROD_CORRELATION": True,
              "POWER_POOL_CORRELATION": True}
    checks.update(kw.pop("checks", {}))
    base = dict(candidate_id="pp1", status="complete", sharpe=1.2, fitness=0.6,
                turnover=0.06, returns=0.04, sub_universe_sharpe=0.9,
                sub_universe_cutoff=0.5, self_correlation=0.2, checks=checks,
                check_values={"LOW_SHARPE": {"value": 1.2, "limit": 1.58},
                              "LOW_FITNESS": {"value": 0.6, "limit": 1.0}})
    base.update(kw)
    return ResultRecord(**base)


@pytest.fixture(scope="module")
def main():
    return load_config(MAIN_CONFIG)


# ------------------------------------------------------------------ candidates

def test_track_is_stored_only_when_set_and_not_hashed():
    pp = cand()
    assert CandidateRecord.from_dict(pp.to_dict()).track == "power_pool"
    regular = replace(pp, track=None)
    assert "track" not in regular.to_dict()
    assert experiment_hash(pp) == experiment_hash(regular)
    with pytest.raises(Exception):
        cand(track="atom").validate()


# ------------------------------------------------------------------ decision rules

def test_power_pool_rules_replace_the_regular_bars(main, playbook):
    r = result()
    regular = evaluate(r, main.for_settings("ASI", 1), playbook)
    assert regular.decision != "accept"
    d = evaluate(r, main.for_candidate(cand()), playbook)
    assert d.decision == "accept", d.reasons
    gates = {g.name: g for g in d.gate_results}
    assert gates["sharpe"].threshold == 1.0 and gates["sharpe"].passed is True
    assert "fitness" not in gates and "brain:LOW_FITNESS" not in gates
    assert "brain:LOW_2Y_SHARPE" not in gates


def test_power_pool_sharpe_bar_is_ours_not_brains(main, playbook):
    d = evaluate(result(sharpe=0.9), main.for_candidate(cand()), playbook)
    assert d.decision != "accept"
    assert next(g for g in d.gate_results if g.name == "sharpe").passed is False


@pytest.mark.parametrize("check,cls", [("PROD_CORRELATION", "prod_correlation"),
                                       ("POWER_POOL_CORRELATION", "prod_correlation"),
                                       ("LOW_ASI_JPN_SHARPE", "japan"),
                                       ("LOW_ROBUST_UNIVERSE_SHARPE.WITH_RATIO", "sub_universe")])
def test_checks_that_stay_gates(main, playbook, check, cls):
    d = evaluate(result(checks={check: False}), main.for_candidate(cand()), playbook)
    assert d.decision in ("repair", "reject") and d.failure_class == cls


def test_power_pool_correlation_pending_holds_the_alpha(main, playbook):
    checks = {k: v for k, v in result().checks.items() if k != "POWER_POOL_CORRELATION"}
    r = result(checks=checks, notes=["brain_check_not_counted: POWER_POOL_CORRELATION='PENDING'"])
    r = replace(r, checks=checks)
    assert evaluate(r, main.for_candidate(cand()), playbook).decision == "pending"
    # a regular alpha keeps it a submission check, which a PENDING never blocks
    assert "POWER_POOL_CORRELATION" in main.gates.submission_checks


def test_a_config_without_power_pool_rules_refuses_power_pool_alphas(config):
    assert config.power_pool is None
    with pytest.raises(ConfigError):
        config.for_candidate(cand())


def test_pipeline_tags_power_pool_accepts(memory, playbook, main):
    c = cand()
    memory.put_candidate(c)
    out = Pipeline(main, playbook, client=None, memory=memory)._evaluate(c, result())
    assert out.decision == "accept"
    assert power_pool.is_power_pool_accept(out.decision_record)
    assert not any("[Power Pool + Regular]" in x for x in out.decision_record.reasons)


# ------------------------------------------------------------------ description

def test_description_template():
    assert power_pool.description_problems(DESC) == []
    assert power_pool.description_problems("Idea: short")
    shuffled = DESC.replace("Idea:", "X:") + " Idea: late part of the text here."
    assert any("out of order" in p for p in power_pool.description_problems(shuffled))
    text = power_pool.description_text("[blend partner=x] " + DESC + "\n\nBlend mechanism: y")
    assert text.splitlines()[0].startswith("Idea:") and len(text.splitlines()) == 3
    assert "Blend mechanism" not in text


# ------------------------------------------------------------------ Generator

def pp_settings():
    return GenerationSettings.from_mapping({
        "region": "ASI", "universe": "MINVOL1M", "delay": 1, "decay": 4,
        "neutralization": "INDUSTRY", "truncation": 0.08, "start_date": "2014-01-01",
        "end_date": "2023-12-31", "dataset": "fundamental23", "max_trade": True,
        "track": "power_pool"})


def test_generator_writes_power_pool_alphas():
    cfg = replace(load_generator_config(ROOT / "config" / "generator.yaml"),
                  min_signal_sources=None)
    first = json.dumps({"alphas": [{"expression": GOOD, "hypothesis": DESC},
                                   {"expression": BIG, "hypothesis": DESC},
                                   {"expression": "rank(ebit / assets)", "hypothesis": "plain"}]})
    fixed = json.dumps({"alphas": [{"expression": "rank(ts_delta(cashflow_op / assets, 252))",
                                    "hypothesis": DESC}]})
    llm = ScriptedLLMClient([first, fixed])
    res = AlphaGenerator(llm, SPEC, pp_settings(), cfg).generate(
        Source("hypothesis", "profit trend"), 3, batch_id="b1")
    assert "<power_pool>" in llm.calls[0]["user"]
    assert len(res.candidates) == 2
    assert all(c.track == "power_pool" and c.max_trade == "ON" for c in res.candidates)
    # the over-shape and undescribed alphas were sent back once with the reasons
    retry = llm.calls[1]["user"]
    assert "4 data fields" in retry and "Power Pool description lacks" in retry


# ------------------------------------------------------------------ plan and run

def test_theme_plan_gives_every_arm_and_seed_the_track(tmp_path):
    plan = tmp_path / "pp.yaml"
    plan.write_text("""
power_pool: {theme: "ASI test", ends: 2026-12-20, max_trade: ON}
defaults: {start_date: 2014-01-01, end_date: 2023-12-31, truncation: 0.08}
regions:
  ASI:
    settings: {universe: MINVOL1M, neutralization: INDUSTRY, decay: 4}
    arms:
      - {dataset: fundamental23, delay: 1, hypotheses: ["an idea"]}
seeds:
  - {expression: "rank(ebit / assets)", dataset: fundamental23, region: ASI, delay: 1}
""")
    theme = load_theme(plan)
    assert theme.name == "ASI test" and theme.max_trade == "ON" and theme.ends.isoformat() == "2026-12-20"
    (arm,) = load_plan(plan)
    assert (arm.settings.track, arm.settings.max_trade) == ("power_pool", "ON")
    (seed,) = load_seeds(plan)
    assert seed.settings.track == "power_pool"
    assert load_theme(ROOT / "config" / "research_plan.v5.yaml") is None
    assert all(a.settings.track is None for a in load_plan(ROOT / "config" / "research_plan.v5.yaml"))


def test_shipped_theme_plan_loads():
    theme = load_theme(ROOT / "config" / "research_plan.pp_asi.yaml")
    arms = load_plan(ROOT / "config" / "research_plan.pp_asi.yaml")
    assert theme is not None and {a.settings.region for a in arms} == {"ASI"}
    assert all(a.settings.track == "power_pool" and a.settings.max_trade == "ON" for a in arms)


def test_only_alphas_that_fit_go_to_brain():
    run = ResearchRun.__new__(ResearchRun)
    run.spec, run._mtyped, run._typed = SPEC, {}, None
    orig = cand(candidate_id="o1")
    revision = cand(candidate_id="o1_c1", expression=BIG, lever="critic_revision", parent_id="o1")
    other = cand(candidate_id="o2", expression=BIG)
    regular = cand(candidate_id="r1", expression=BIG, track=None)
    log = {}
    out = run._power_pool_fit([revision, other, regular], [orig, other, regular], log)
    assert [c.candidate_id for c in out] == ["o1", "r1"]
    assert {d[0] for d in log["power_pool_dropped"]} == {"o1_c1", "o2"}


def test_repair_children_that_break_the_shape_are_dropped():
    agent = RepairAgent.__new__(RepairAgent)
    agent.spec, agent.markets, agent.datafields = SPEC, None, None
    out = RepairOutcome(parent_id="pp1")
    out.children = [cand(candidate_id="pp1_r1a", lever="increase_decay", decay=8),
                    cand(candidate_id="pp1_r1b", lever="breadth_blend", expression=BIG)]
    agent._fit_power_pool(out)
    assert [c.candidate_id for c in out.children] == ["pp1_r1a"]
    assert any("breaks the Power Pool shape" in n for n in out.notes)


def test_repair_model_is_told_the_shape():
    d = DecisionRecord(candidate_id="pp1", decision="repair", failure_class="sub_universe",
                       gate_results=[], reasons=["robust universe"])
    text = repair_user(cand(), Lever("model_repair", None), d, {}, None, SPEC.operators,
                       power_pool=SPEC.power_pool)
    assert "This is a Power Pool alpha" in text and "at most 8 operators" in text
    assert "Power Pool alpha" not in repair_user(cand(track=None), Lever("model_repair", None),
                                                 d, {}, None, SPEC.operators)


def test_alphas_of_the_other_track_map_to_no_arm():
    run = ResearchRun.__new__(ResearchRun)
    run.theme, run.generator_config = None, load_generator_config(ROOT / "config" / "generator.yaml")
    pv = run.generator_config.prompt_version
    key = ("fundamental23", "ASI", pv, "m", 1)
    run.arms = {key: object()}
    pp = cand(prompt_version=pv)
    assert run._arm_of(pp, "m") is None
    assert run._arm_of(replace(pp, track=None), "m") == key
    run.theme = load_theme(ROOT / "config" / "research_plan.pp_asi.yaml")
    assert run._arm_of(pp, "m") == key and run._arm_of(replace(pp, track=None), "m") is None

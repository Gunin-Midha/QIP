"""Power Pool theme runs focus on Power Pool alphas (owner 2026-12-02), while regular runs
keep their own rules. Run rs20261202154525 lost every round-1 alpha to the Generator's
regular structure rule (two sources, one field not heavily used), which refused the plan's
own ideas, including the shape of the submitted Jj3oN3Oe (ebit / assets, both fields over
500 BRAIN alphas)."""

import json
from dataclasses import replace

from alpha_research import power_pool
from alpha_research.config import load_config
from alpha_research.generator import (AlphaGenerator, Source, build_system_prompt,
                                      load_generator_config, power_pool_lessons_for)
from alpha_research.llm import ScriptedLLMClient
from alpha_research.prompts import brain_context
from alpha_research.repair_agent import RepairAgent
from alpha_research.schemas import DecisionRecord, GateResult, ResultRecord

from conftest import MAIN_CONFIG, ROOT
from test_power_pool_track import DESC, GOOD, SPEC, cand, pp_settings
from test_prod_model_call import playbook

CFG = load_generator_config(ROOT / "config" / "generator.yaml")
META = {
    "ebit": {"dataset": "fundamental23", "category": "fundamental", "type": "MATRIX",
             "alpha_count": 2493, "description": "Earnings before interest and taxes"},
    "assets": {"dataset": "fundamental23", "category": "fundamental", "type": "MATRIX",
               "alpha_count": 6078, "description": "Total assets"},
    "loan_rate": {"dataset": "shortinterest3", "category": "shortinterest", "type": "MATRIX",
                  "alpha_count": 40, "description": "Mean loan rate"},
    "anl_up": {"dataset": "analyst69", "category": "analyst", "type": "MATRIX",
               "alpha_count": 12, "description": "Estimates raised"},
}
FIELDS = list(META)
LOAN = "rank(-ts_std_dev(loan_rate, 21))"   # one signal field


def generate(settings, replies):
    llm = ScriptedLLMClient([json.dumps(r) for r in replies])
    gen = AlphaGenerator(llm, SPEC, settings, CFG, datafields=FIELDS, field_meta=META)
    res = gen.generate(Source("hypothesis", "profit trend"), 2, batch_id="b1")
    return res, llm


def test_power_pool_alphas_skip_the_regular_structure_rule():
    alphas = {"alphas": [{"expression": GOOD, "hypothesis": DESC},
                         {"expression": LOAN, "hypothesis": DESC}]}
    res, llm = generate(pp_settings(), [alphas])
    assert len(res.candidates) == 2 and not res.rejected and len(llm.calls) == 1
    # the same alphas as regular ones are sent back: heavily used fields, one source
    regular = replace(pp_settings(), track=None, max_trade=None)
    res, llm = generate(regular, [alphas, alphas])
    assert not res.candidates and len(llm.calls) == 2
    errors = " ".join(e for r in res.rejected for e in r.errors)
    assert "heavily used" in errors and "one signal source" in errors


def test_power_pool_request_asks_for_one_idea_not_blends():
    alphas = {"alphas": [{"expression": GOOD, "hypothesis": DESC}]}
    _, llm = generate(pp_settings(), [alphas])
    system, user = llm.calls[0]["system"], llm.calls[0]["user"]
    assert "must be a blend across datasets" not in user
    assert "submission description in the three-label form" in user
    assert "independent sources of information" not in system
    assert "good second parts for a blend" not in system
    assert "do not add an unrelated field just to dilute it" in system
    assert "Japan robustness" in system            # the ASI Power Pool lesson
    # a regular arm keeps the structure rule and the blend request
    _, llm = generate(replace(pp_settings(), track=None, max_trade=None), [alphas, alphas])
    assert "independent sources of information" in llm.calls[0]["system"]
    assert "must be a blend across datasets" in llm.calls[0]["user"]


def test_power_pool_lessons_replace_category_and_learned_lessons():
    texts = power_pool_lessons_for(CFG, "ASI")
    assert texts[0].startswith("ASI") and "three fields" in texts[1]
    assert dict(CFG.category_lessons)["all"] not in texts
    assert power_pool_lessons_for(CFG, "CHN")[-1] == dict(CFG.region_lessons)["CHN"]
    gen = AlphaGenerator(ScriptedLLMClient([json.dumps({"alphas": [
        {"expression": GOOD, "hypothesis": DESC}]})]), SPEC, pp_settings(), CFG,
        datafields=FIELDS, field_meta=META)
    gen.learned = ["LEARNED: blend analyst breadth at weight 2"]
    gen.generate(Source("hypothesis", "x"), 1, batch_id="b2")
    assert "LEARNED" not in gen.llm.calls[0]["system"]


def test_every_agent_is_told_the_power_pool_bar():
    config = load_config(MAIN_CONFIG)
    seen = {("ASI", 1): {"LOW_SHARPE": 2.07, "LOW_FITNESS": 1.0, "HIGH_TURNOVER": 0.7}}
    pp = brain_context(config.for_track("power_pool"), ["ASI"], seen, power_pool=SPEC.power_pool)
    assert "Sharpe at least 1; no fitness bar" in pp
    assert "at most 8 operators" in pp and "at most 3 distinct data fields" in pp
    assert "Sharpe >= 2.07" not in pp and "turnover <= 70%" in pp
    assert "Fitness at least" not in pp
    regular = brain_context(config, ["ASI"], seen)
    assert "Power Pool" not in regular and "Sharpe >= 2.07" in regular


def test_power_pool_repairs_get_no_blends(memory, candidate):
    gates = [GateResult("brain:PROD_CORRELATION", False, 0.74, 0.7, "")]
    d = DecisionRecord("pp1", "repair", "prod_correlation", gate_results=gates,
                       reasons=["brain:PROD_CORRELATION failed"])
    r = ResultRecord("pp1", "complete", sharpe=1.4, fitness=0.8,
                     check_values={"PROD_CORRELATION": {"value": 0.74, "limit": 0.7}})
    reply = json.dumps({"expression": "rank(-ts_std_dev(loan_rate, 63))", "explanation": "x"})
    llm = ScriptedLLMClient([reply])
    agent = RepairAgent(playbook(), SPEC, memory, llm=llm, field_meta={None: META})
    out = agent.repair_wave(cand(expression=LOAN, dataset="shortinterest3"), d, r, size=2)
    assert not any(c.lever == "blend_other_dataset" for c in out.children)
    assert any("Power Pool alpha" in n and "no blends" in n for n in out.notes)


def test_regular_runs_learn_levers_from_regular_repairs_only(memory, candidate):
    rows = [{"candidate": cand(candidate_id="a")},
            {"candidate": cand(candidate_id="b", track=None)}]
    assert [r["candidate"].candidate_id for r in power_pool.regular_outcomes(rows)] == ["b"]
    agent = RepairAgent(playbook(), SPEC, memory)
    assert agent.track is None


def test_region_rotation_counts_regular_alphas_only(memory):
    for c in (cand(candidate_id="pp1"), cand(candidate_id="reg1", track=None, max_trade=None)):
        memory.put_candidate(c)
        memory.put_result(ResultRecord(c.candidate_id, "complete", sharpe=1.0))
    assert memory.simulations_by_region()["ASI"]["simulations"] == 1

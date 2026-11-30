"""Fixes after run rs20261128135258 (2026-11-28, ASI/CHN/GBR, 50 simulations, no accept):

1. CHN parents decided repair while CHN flips were on kept getting repair waves after the
   flips were turned off (6 breadth blends of alphas at Sharpe -2.2 to -5.2, all negative):
   run-start re-evaluation decides them again under the current flip rules.
2. CHN direction and trading costs: four CHN flips fit flipped return = -return - 2 x 0.22 x
   turnover (``repair.flip_cost``); a negative CHN alpha whose estimated flip is a near miss
   goes sign first; fresh CHN alphas get at least decay 10 (``critic.min_decay``).
3. BRAIN refused ``ts_backfill(x, 5, std=2.0)`` ('Unknown attribute "std"'): an argument
   name outside the operator's signature is a validator error (``extra_keywords`` aside).
4. Request sizes: Qwen's limit counts input tokens only (no output reserve inside it); the
   Lesson Writer's evidence really shrinks to its target; the Blend Planner has a budget."""

import dataclasses
import json

import pytest

from alpha_research import evaluator
from alpha_research.blend_planner import BlendConfig, BlendPlanner, PartnerCandidate
from alpha_research.brain_client import FixtureBrainClient
from alpha_research.config import ConfigError, load_config
from alpha_research.critic import Critic, DebateJudge, review_and_debate
from alpha_research.fastexpr import FastExprSpec, analyze
from alpha_research.llm import RequestFitClient, RequestTooLarge
from alpha_research.lessons import trimmed
from alpha_research.pipeline import Pipeline
from alpha_research.repair_agent import RepairAgent
from alpha_research.research import load_agents_config
from alpha_research.schemas import DecisionRecord, ResultRecord

from conftest import FIXTURES, ROOT
from test_rescue_lessons import SPEC

CHN = dict(region="CHN", universe="TOP2000U", neutralization="INDUSTRY")


# ---- 3. argument names outside the signature ----

def test_unknown_argument_name_is_an_error_but_listed_extras_pass():
    a = analyze("rank(ts_delta(ts_backfill(close, 5, std=2.0), 21))", SPEC)
    assert not a.ok and any("unknown argument name 'std'" in e for e in a.errors)
    assert analyze('ts_backfill(vwap, 60, ignore="NAN")', SPEC).ok   # extra_keywords
    assert analyze("ts_backfill(vwap, 60, k=2)", SPEC).ok             # in the signature


def test_extra_keywords_must_name_known_operators():
    raw = {"operators": ["rank(x)"], "groups": [], "base_fields": ["close"], "constants": [],
           "extra_keywords": {"no_such_op": ["a"]}}
    with pytest.raises(ConfigError):
        FastExprSpec.from_dict(raw)


# ---- 2. flips priced with CHN's trading costs ----

def test_flip_estimate_reproduces_the_measured_chn_flips():
    # hand_20261128_chn_flip_231: -5.23 at returns -38.66%, turnover 79.8% -> +0.47
    r = ResultRecord("x", "complete", sharpe=-5.23, returns=-0.3866, turnover=0.7982)
    s, _ = evaluator.flip_estimate(r, 0.22)
    assert s == pytest.approx(0.47, abs=0.05)
    assert evaluator.flip_estimate(dataclasses.replace(r, sharpe=1.0, returns=0.1), 0.22) is None
    assert evaluator.flip_estimate(r, None) is None


def _chn_config(config):
    return dataclasses.replace(config, repair=dataclasses.replace(
        config.repair, flip_short_restricted=False, flip_cost={"CHN": 0.22},
        near_miss_share={"sharpe": 0.6, "fitness": 0.5}))


def _negative(turnover, returns=-0.10):
    return ResultRecord("c1", "complete", sharpe=-2.0, fitness=-1.6, returns=returns,
                        turnover=turnover, checks={"LOW_SHARPE": False, "LOW_FITNESS": False},
                        check_values={"LOW_SHARPE": {"value": -2.0, "limit": 2.07},
                                      "LOW_FITNESS": {"value": -1.6, "limit": 1.0}})


def test_low_turnover_chn_negative_goes_to_a_cost_priced_flip(config, playbook, memory,
                                                              candidate):
    p = Pipeline(_chn_config(config), playbook, FixtureBrainClient(FIXTURES / "brain_results"),
                 memory)
    c = candidate(**CHN)
    # turnover 5%: flip estimated at Sharpe ~1.56 -> near miss
    d = p._base_decision(c, _negative(0.05))
    assert (d.decision, d.failure_class) == ("repair", "sharpe")
    assert any(r.startswith(evaluator.SIGN_FIRST) for r in d.reasons)
    assert any(evaluator.COST_FLIP in r for r in d.reasons)
    # turnover 40%: the costs eat the flip (estimate ~0.24) -> reject
    d = p._base_decision(c, _negative(0.40))
    assert d.decision == "reject"
    # the Repair Agent flips it although CHN is short-restricted
    agent = RepairAgent(playbook, SPEC, memory)
    lever = next(l for l in playbook.entries["sharpe"] if l.name == "flip_sign")
    cost = DecisionRecord("c1", "repair", "sharpe", [], False, [],
                          ["sign first: x", f"{evaluator.COST_FLIP}: Sharpe 1.5"])
    out = agent._apply(c, lever, cost, _negative(0.05), None, [],
                       type("O", (), {"notes": []})())
    assert out.expression.startswith("-")


def test_real_config_prices_chn_flips():
    real = load_config(ROOT / "config" / "thresholds.yaml")
    assert real.repair.cost_of_flip("CHN") == pytest.approx(0.22)
    assert real.repair.cost_of_flip("USA") is None   # flips mirror there


# ---- 1. repairs decided under the old flip rule ----

def test_reevaluation_rejects_chn_repairs_decided_while_flips_were_on(config, playbook, memory,
                                                                      candidate):
    on = dataclasses.replace(config, repair=dataclasses.replace(
        config.repair, flip_short_restricted=True, near_miss_share={"sharpe": 0.6}))
    c = candidate(**CHN)
    memory.put_candidate(c)
    r = _negative(0.40, returns=-0.30)
    memory.put_result(dataclasses.replace(r, candidate_id=c.candidate_id))
    client = FixtureBrainClient(FIXTURES / "brain_results")
    d = Pipeline(on, playbook, client, memory)._evaluate(
        c, dataclasses.replace(r, candidate_id=c.candidate_id)).decision_record
    assert d.decision == "repair"
    off = dataclasses.replace(on, repair=dataclasses.replace(on.repair,
                                                             flip_short_restricted=False))
    p = Pipeline(off, playbook, client, memory)
    outs = p.reevaluate_rejected()
    assert [(o.candidate_id, o.decision) for o in outs] == [(c.candidate_id, "reject")]
    assert p.reevaluate_rejected() == []   # decided once, not again at every start


# ---- 2. Critic: smallest decay in high-cost markets ----

def test_fresh_chn_alpha_gets_the_markets_smallest_decay(candidate):
    critic = Critic(SPEC, min_decay={"CHN": 10})
    c = candidate(candidate_id="g1", expression="rank(ts_delta(close, 20))", decay=3, **CHN)
    child = review_and_debate([c], {}, critic, DebateJudge()).to_simulate[0]
    assert (child.candidate_id, child.decay, child.lever) == ("g1_c1", 10, "critic_revision")
    usa = candidate(candidate_id="u1", expression=c.expression, decay=3)
    assert review_and_debate([usa], {}, critic, DebateJudge()).to_simulate == [usa]
    slow = candidate(candidate_id="g2", expression=c.expression, decay=12, **CHN)
    assert review_and_debate([slow], {}, critic, DebateJudge()).to_simulate == [slow]


def test_real_agents_config_sets_chn_min_decay_and_qwen_input_limit():
    agents = load_agents_config(ROOT / "config" / "agents.yaml")
    assert agents.min_decay == {"CHN": 10}
    pace = agents.models.pace["groq:qwen/qwen3.8-27b"]
    assert pace["input_tokens_per_minute"] == 7000 and "tokens_per_minute" not in pace
    assert agents.blend.max_prompt_chars == 14000


# ---- 4. request sizes ----

class Host:
    model = "groq:fake/qwen"
    provider = "fake"

    def __init__(self):
        self.caps, self.last_prompt_tokens = [], 2000

    def complete(self, system, user, *, max_output=4096):
        self.caps.append(max_output)
        return "{}"


def test_input_only_limit_keeps_the_output_cap_out_of_the_prompt_budget():
    prompt = "x" * 19000   # ~6,300 tokens at 3 characters a token
    tight = RequestFitClient(Host(), 7000)
    tight.measured = 3.0
    with pytest.raises(RequestTooLarge):   # 6,334 + 1,024 + 200 > 7,000
        tight.complete("", prompt, max_output=2048)
    host = Host()
    fits = RequestFitClient(host, 7000, input_only=True)
    fits.measured = 3.0
    fits.complete("", prompt, max_output=2048)   # 6,334 + 200 <= 7,000
    assert host.caps == [2048]                   # cap not squeezed into the input limit


def test_lessons_evidence_really_shrinks_to_its_target():
    ev = {"change_effects": [{"scope": "all", "lever": f"l{i}", "n": i, "text": "y" * 200}
                             for i in range(40)],
          "production_correlation_by_data": [{"scope": "all", "data": f"d{i}", "n": i}
                                             for i in range(10)],
          "failure_profile": [], "described_changes": []}
    for cap in (6000, 3000, 1500):
        out = trimmed(ev, cap)
        assert len(json.dumps(out, separators=(",", ":"))) <= cap
    # the largest groups stay
    assert trimmed(ev, 3000)["change_effects"][0]["n"] == 39


def test_blend_planner_cuts_partner_datasets_to_its_budget(candidate):
    seen = []

    class Planner:
        model = "fake"

        def complete(self, system, user, *, max_output=4096):
            seen.append(len(system) + len(user))
            return json.dumps({"variants": [], "partner_alone": []})

    cands = [PartnerCandidate(dataset=f"ds{i}", category="analyst",
                              fields=[(f"ds{i}_field_{j}" + "_x" * 30, {}) for j in range(8)])
             for i in range(10)]
    cfg = dataclasses.replace(BlendConfig(enabled=True), max_prompt_chars=9000)
    plan = BlendPlanner(SPEC, cfg, llm=Planner()).plan(
        candidate(**CHN), None, None, {"prod_correlation"}, cands, catalog=None,
        outcomes=[], meta={}, max_variants=2, metrics={}, tried=[])
    assert seen and (seen[0] <= 9000 or len(plan.candidates) == 2)
    assert len(plan.candidates) < 10
    assert any("prompt budget" in n for n in plan.notes)

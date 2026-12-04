"""Signal search (signal_search.py, owner 2026-12-01): field scans, root waves (strong roots
get blends, roots with some signal get factor neutralizations) and generation-only models."""
import dataclasses
from datetime import date
from types import SimpleNamespace

import pytest

from alpha_research import signal_search as ss
from alpha_research.config import ConfigError
from alpha_research.research import (Budget, FallbackLLM, ModelsConfig, models_config_from_dict)
from alpha_research.schemas import CandidateRecord, DecisionRecord, ResultRecord

from test_research import (AGENTS, ARM, GEN_CONFIG, ONE_MODEL, SETTINGS, SPEC, RouterLLM,
                           StubBrain, make_run)

CFG = ss.RootWaveConfig(enabled=True)


def result(sharpe, rn=None, status="complete"):
    alt = {"risk_neutralized": {"sharpe": rn}} if rn is not None else {}
    return SimpleNamespace(status=status, sharpe=sharpe, alt_stats=alt)


def cand(lever=None):
    return SimpleNamespace(lever=lever, hypothesis="")


# ---------------------------------------------------------------- root classification

@pytest.mark.parametrize("sharpe, rn, mirrors, kind", [
    (1.25, None, True, "strong"),      # 1.25 >= 0.76 x 1.58
    (-1.30, None, True, "strong"),     # its flip mirrors
    (-1.30, None, False, None),        # CHN: a flip does not mirror, no usable signal
    (0.80, None, True, "grid"),        # 0.80 >= 0.4 x 1.58
    (0.30, 1.40, True, "grid"),        # risk-neutralized signal: the grid realises it
    (0.30, None, True, None),
])
def test_root_kind(sharpe, rn, mirrors, kind):
    assert ss.root_kind(cand(), result(sharpe, rn), 1.58, mirrors, CFG)[0] == kind


def test_only_roots_and_complete_results_count():
    assert ss.root_kind(cand("increase_decay"), result(1.5), 1.58, True, CFG)[0] is None
    # a scan has no hypothesis: neutralizations only, never blends (2026-12-01)
    assert ss.root_kind(cand("field_scan"), result(1.5), 1.58, True, CFG)[0] == "grid"
    assert ss.root_kind(cand("critic_revision"), result(1.5), 1.58, True, CFG)[0] == "strong"
    assert ss.root_kind(cand(), result(1.5, status="timeout"), 1.58, True, CFG)[0] is None
    off = dataclasses.replace(CFG, enabled=False)
    assert ss.root_kind(cand(), result(1.5), 1.58, True, off)[0] is None


# ---------------------------------------------------------------- field choice

def meta_fixture():
    def f(ds, n, cov=0.9, typ="MATRIX", desc="Operating income of the company"):
        return {"dataset": ds, "alpha_count": n, "coverage": cov, "type": typ,
                "category": "fundamental", "description": desc,
                "dataset_alpha_count": 5000 if ds != "thin1" else 20}
    return {
        "fa_a": f("fund1", 30), "fa_b": f("fund1", 10), "fa_c": f("fund1", 12),
        "fb_a": f("fund2", 20), "fb_b": f("fund2", 40),
        "crowded_x": f("fund2", 9000),                    # heavily used
        "low_cov": f("fund2", 5, cov=0.05),
        "ident": f("fund2", 5, typ="SYMBOL"),
        "vec_v": f("fund2", 8, typ="VECTOR"),
        "thin_a": f("thin1", 3),
        "used_one": f("fund1", 15),
    }


def test_choose_fields_spreads_over_datasets_and_skips_what_it_should():
    cfg = ss.ScanConfig(enabled=True, per_dataset=2)
    out = ss.choose_fields(meta_fixture(), SPEC, GEN_CONFIG, {"used_one"}, cfg, 10)
    assert "crowded_x" not in out and "low_cov" not in out and "ident" not in out
    assert "used_one" not in out
    # at most 2 per dataset, datasets in turn, thin datasets after the others
    assert sum(1 for f in out if f.startswith("fa_")) == 2
    assert out.index("thin_a") > max(out.index(f) for f in out if not f.startswith("thin"))
    assert len(out) == 5


def test_scan_expressions_wrap_vectors_and_tag_round_trips():
    cfg = ss.ScanConfig(enabled=True)
    assert ss.scan_expressions("vec_v", meta_fixture(), cfg) == \
        ["rank(ts_backfill(vec_avg(vec_v), 63))"]
    assert ss.scan_expressions("fa_a", meta_fixture(), cfg) == ["rank(ts_backfill(fa_a, 63))"]
    c = SimpleNamespace(hypothesis=f"{ss.scan_tag('fa_a')} Field scan: fa_a")
    assert ss.scanned_field(c) == "fa_a"


def test_scan_lines_put_the_arms_dataset_first():
    meta = meta_fixture()
    scans = {"fa_a": 0.6, "fb_a": -1.1, "fb_b": 0.2}
    cfg = ss.ScanConfig(enabled=True, show_min_sharpe=0.5)
    assert ss.scan_lines(scans, meta, "fund1", cfg) == [("fa_a", 0.6), ("fb_a", -1.1)]
    # where flips do not mirror (CHN) a negative result is no hint: left out
    assert ss.scan_lines(scans, meta, "fund1", cfg, mirrors=False) == [("fa_a", 0.6)]


def test_scan_skips_class_and_code_ids():
    meta = meta_fixture()
    meta["industry_classification_level2"] = dict(meta["fa_a"])
    meta["div_currency_code_x"] = dict(meta["fa_a"])
    cfg = ss.ScanConfig(enabled=True, per_dataset=20,
                        skip_names=("classification|_code_",))
    out = ss.choose_fields(meta, SPEC, GEN_CONFIG, set(), cfg, 30)
    assert "industry_classification_level2" not in out and "div_currency_code_x" not in out


@pytest.mark.parametrize("raw, match", [
    ({"per_region": -1}, "per_region"),
    ({"forms": ["rank(x)"]}, "forms"),
    ({"nope": 1}, "unknown keys"),
])
def test_scan_config_errors(raw, match):
    with pytest.raises(ConfigError, match=match):
        ss.ScanConfig.from_dict(raw)


def test_root_wave_config_errors():
    with pytest.raises(ConfigError, match="strong_share"):
        ss.RootWaveConfig.from_dict({"strong_share": 0})


# ---------------------------------------------------------------- generation-only models

def test_generation_only_models_serve_no_other_agent(memory, config, playbook):
    models = dataclasses.replace(
        ONE_MODEL, generator=("claude-test", "gemini-gen"),
        critic=("gemini-gen", "gemini-test", "claude-test"), generation_only=("gemini-gen",))
    agents = dataclasses.replace(AGENTS, models=models)
    run = make_run(memory, config, playbook, agents=agents)
    assert "gemini-gen" not in [m.model for m in run.fallback("claude-test").models]
    assert "gemini-gen" not in run.critics
    primary, _ = run._critics_for(ARM)
    assert primary == "gemini-test"
    assert models.primary_critic("claude-test") == "gemini-test"


def test_generation_only_must_be_a_generator_and_no_agent_model():
    base = {"default": "claude-x", "generator": ["claude-x", "gemini-y"], "critic": ["gemini-z"],
            "shadow_critics": False}
    assert models_config_from_dict({**base, "generation_only": ["gemini-y"]}).generation_only \
        == ("gemini-y",)
    with pytest.raises(ConfigError, match="not a generator"):
        models_config_from_dict({**base, "generation_only": ["gemini-q"]})
    with pytest.raises(ConfigError, match="generation_only"):
        models_config_from_dict({**base, "repair": "gemini-y", "generation_only": ["gemini-y"]})


# ---------------------------------------------------------------- in the research loop

FIELDS = ["fa_a", "fa_b", "fb_a", "fb_b", "vec_v"]


class ScanBrain(StubBrain):
    """Scans of fa_* come back at Sharpe 0.72 (a grid root at bar 1.25), the rest at 0.40;
    everything else as StubBrain."""

    def submit(self, c):
        if c.lever == "field_scan":
            self.submitted.append(c)
            fid = "sim_shp_03" if "fa_" in c.expression else "sim_shp_05"
            self.fx.register(c.candidate_id, fid)
            return self.fx.submit(c)
        if c.lever and c.lever.startswith("neutralize"):
            self.submitted.append(c)
            self.fx.register(c.candidate_id, "sim_shp_05")
            return self.fx.submit(c)
        return super().submit(c)


def scan_run(memory, config, playbook, brain, **scan):
    meta = {f: m for f, m in meta_fixture().items() if f in FIELDS}
    agents = dataclasses.replace(
        AGENTS, field_scan=ss.ScanConfig(enabled=True, per_region=4, per_dataset=2, **scan),
        root_waves=dataclasses.replace(CFG, max_resume=0))
    run = make_run(memory, config, playbook, brain=brain, agents=agents,
                   budget=Budget(max_simulations=10, per_round=4, max_llm_calls=100))
    run.markets[("USA", 1)] = (FIELDS, meta)
    from alpha_research.fastexpr import catalog
    run._mtyped[("USA", 1)] = catalog(FIELDS, meta)
    return run


def test_field_scan_runs_first_outside_the_budget_and_grid_roots_get_neutralizations(
        memory, make_config, playbook):
    brain = ScanBrain()
    run = scan_run(memory, make_config(simulator__max_concurrent=4), playbook, brain)
    report = run.run(3)
    scans = [c for c in brain.submitted if c.lever == "field_scan"]
    assert len(scans) == 4 and report["field_scan"]["simulations"] == 4
    assert report["field_scan"]["planned"] == 4 and report["field_scan"]["not_run"] == 0
    # scans fill the idle slots of the rounds' batches (2026-12-01): the first batch goes
    # out with the round's own alphas, never as a scan-only phase before it
    assert brain.submitted[0].lever != "field_scan"
    # scans are not counted in the run's simulation budget
    assert report["simulations_used"] == len(brain.submitted) - 4
    assert all(c.model == ss.SCAN_MODEL and ss.scanned_field(c) for c in scans)
    # the fa_* scans (Sharpe 0.72, rejected) got a grid wave of factor neutralizations
    grid = [w for w in report["root_waves"] if w["kind"] == "grid"]
    assert grid and all(w["root"].startswith("rs1s_USA") for w in grid)
    assert {f for w in grid for f in w["fixes"]} <= set(CFG.grid_levers)
    kids = [c for c in brain.submitted if c.lever and c.lever.startswith("neutralize")]
    assert kids and all(memory.get_candidate(c.parent_id).lever == "field_scan" for c in kids)
    # the Generator sees the scanned fields with their Sharpe
    gen = run._generator(run._live_arms()[0])
    assert ("fa_a", 0.72) in gen.scanned or ("fa_b", 0.72) in gen.scanned


def test_a_second_run_scans_new_fields(memory, config, playbook):
    scan_run(memory, config, playbook, ScanBrain()).run(1)
    brain = ScanBrain()
    run = scan_run(memory, config, playbook, brain)
    run.run_id = "rs2"
    run.run(1)
    first = {ss.scanned_field(o["candidate"]) for o in memory.candidate_outcomes()
             if o["candidate"].candidate_id.startswith("rs1s")}
    second = {ss.scanned_field(c) for c in brain.submitted if c.lever == "field_scan"}
    assert second and not first & second


def test_strong_root_wave_flips_a_negative_root_first(memory, config, playbook):
    run = make_run(memory, config, playbook)
    c = CandidateRecord(candidate_id="neg_001", expression="rank(ts_delta(close, 5))",
                        region="USA", universe="TOP3000", delay=1, decay=4,
                        neutralization="SUBINDUSTRY", truncation=0.08,
                        start_date=date(2019, 1, 1), end_date=date(2023, 12, 31), dataset="pv1")
    memory.put_candidate(c)
    res = ResultRecord(candidate_id="neg_001", status="complete", sharpe=-1.4, fitness=-1.0)
    dec = DecisionRecord(candidate_id="neg_001", decision="reject", failure_class="sharpe",
                         reasons=[], gate_results=[])
    rep = run.repairer.root_wave(c, dec, res, "strong", grid_levers=CFG.grid_levers)
    assert [k.lever for k in rep.children] == ["flip_sign"]


def test_strong_root_without_partners_falls_back_to_the_grid(memory, config, playbook):
    run = make_run(memory, config, playbook)
    run.repairer.breadth = None
    c = CandidateRecord(candidate_id="pos_001", expression="rank(ts_delta(close, 5))",
                        region="USA", universe="TOP3000", delay=1, decay=4,
                        neutralization="SUBINDUSTRY", truncation=0.08,
                        start_date=date(2019, 1, 1), end_date=date(2023, 12, 31), dataset="pv1")
    memory.put_candidate(c)
    res = ResultRecord(candidate_id="pos_001", status="complete", sharpe=1.4, fitness=0.6)
    dec = DecisionRecord(candidate_id="pos_001", decision="reject", failure_class="fitness",
                         reasons=[], gate_results=[])
    rep = run.repairer.root_wave(c, dec, res, "strong", grid_levers=CFG.grid_levers, size=3)
    assert rep.children and all(k.lever in CFG.grid_levers for k in rep.children)
    assert any("recipe_blend: not applicable" in n for n in rep.notes)
    # a root that already has children gets no root wave
    memory.put_candidate(dataclasses.replace(rep.children[0]))
    again = run.repairer.root_wave(c, dec, res, "strong", grid_levers=CFG.grid_levers)
    assert not again.children and "already has children" in again.notes[0]


def test_scan_prefers_used_fields_and_skips_non_signal_descriptions():
    meta = meta_fixture()
    meta["flagged"] = {**meta["fa_a"], "description": "Presence flag of a 20-F filing"}
    meta["fa_once"] = {**meta["fa_a"], "alpha_count": 1}
    cfg = ss.ScanConfig(enabled=True, per_dataset=9, skip_descriptions=(r"\bflag\b",))
    out = ss.choose_fields(meta, SPEC, GEN_CONFIG, set(), cfg, 20)
    assert "flagged" not in out
    fund1 = [f for f in out if (meta[f]["dataset"] == "fund1")]
    assert fund1[-1] == "fa_once"     # used by fewer than min_field_alphas: last


def test_scans_with_no_idle_slot_run_after_the_last_round(memory, config, playbook):
    brain = ScanBrain()
    run = scan_run(memory, config, playbook, brain)
    run.max_concurrent = 1                     # one at a time: never an idle slot
    report = run.run(1)
    scans = [i for i, c in enumerate(brain.submitted) if c.lever == "field_scan"]
    assert len(scans) == 4 and report["field_scan"]["not_run"] == 0
    assert scans == list(range(len(brain.submitted) - 4, len(brain.submitted)))  # last


def test_a_stop_by_hand_drops_the_waiting_scans(memory, config, playbook):
    run = scan_run(memory, config, playbook, ScanBrain())
    run.max_concurrent = 1
    run._field_scan()
    run.request_stop("test")
    run._finish_scans()
    assert len(run.scan_queue) == 4 and run.scan_used == 0



class SlowScanBrain(ScanBrain):
    """Scans never finish on BRAIN (they time out on our side after max_poll_seconds); the
    clock time of every submission is recorded."""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.at = clock, {}

    def submit(self, c):
        self.at[c.candidate_id] = self.clock()
        if c.lever == "field_scan":
            self.submitted.append(c)
            self.fx.register(c.candidate_id, "sim_to_01")
            return self.fx.submit(c)
        return super().submit(c)


def test_a_slow_scan_does_not_hold_the_next_round_back(memory, make_config, playbook):
    config = make_config(simulator__max_concurrent=4)
    from alpha_research.simulator import VirtualClock
    from alpha_research.research import ResearchRun
    vc = VirtualClock()
    brain = SlowScanBrain(vc.clock)
    meta = {f: m for f, m in meta_fixture().items() if f in FIELDS}
    agents = dataclasses.replace(
        AGENTS, field_scan=ss.ScanConfig(enabled=True, per_region=2, per_dataset=2),
        root_waves=dataclasses.replace(CFG, enabled=False))
    run = ResearchRun(__import__("test_research").plans(), agents,
                      Budget(max_simulations=8, per_round=2, max_llm_calls=100),
                      llm_factory=lambda m, r=RouterLLM(): r, client=brain, config=config,
                      playbook=playbook, spec=SPEC, generator_config=GEN_CONFIG, memory=memory,
                      seed=0, sleep=vc.sleep, clock=vc.clock, run_id="rs1")
    from alpha_research.fastexpr import catalog
    run.markets[("USA", 1)] = (FIELDS, meta)
    run._mtyped[("USA", 1)] = catalog(FIELDS, meta)
    report = run.run(3)
    scans = [c.candidate_id for c in brain.submitted if c.lever == "field_scan"]
    assert len(scans) == 2                         # each submitted once, never again
    first_scan = min(brain.at[i] for i in scans)
    order = [c.candidate_id for c in brain.submitted]
    later = [c for c in brain.submitted if c.lever != "field_scan"
             and order.index(c.candidate_id) > order.index(scans[-1])]
    # alphas of later rounds went to BRAIN while the scans were still running (a scan
    # times out only after max_poll_seconds, 600 s here)
    assert later and min(brain.at[c.candidate_id] for c in later) < first_scan + 600
    assert report["field_scan"]["simulations"] == 2   # resumed and finished at the end


def _negative_root(memory, cid="neg_001"):
    c = CandidateRecord(candidate_id=cid, expression="rank(ts_delta(close, 5))",
                        region="USA", universe="TOP3000", delay=1, decay=4,
                        neutralization="SUBINDUSTRY", truncation=0.08, dataset="pv1",
                        start_date=date(2019, 1, 1), end_date=date(2023, 12, 31))
    memory.put_candidate(c)
    res = ResultRecord(candidate_id=cid, status="complete", sharpe=-1.4, fitness=-1.0)
    dec = DecisionRecord(candidate_id=cid, decision="reject", failure_class="sharpe",
                         reasons=[], gate_results=[])
    memory.put_result(res)
    memory.put_decision(dec)
    return c, dec, res


def test_queued_children_never_share_an_id(memory, config, playbook):
    """Run rs20261201142615 crashed: a resumed repair wave and a root wave of the same alpha
    both named a child '_r1a' (memory had neither until it went to BRAIN)."""
    run = make_run(memory, config, playbook)
    c, dec, res = _negative_root(memory)
    first = run.repairer.root_wave(c, dec, res, "strong", grid_levers=CFG.grid_levers)
    second = run.repairer.root_wave(c, dec, res, "strong", grid_levers=CFG.grid_levers)
    ids = [k.candidate_id for k in first.children + second.children]
    assert ids and len(ids) == len(set(ids))


def test_a_root_with_an_open_repair_wave_gets_no_root_wave(memory, config, playbook):
    agents = dataclasses.replace(AGENTS, root_waves=dataclasses.replace(CFG, max_resume=3))
    run = make_run(memory, config, playbook, agents=agents)
    c, dec, res = _negative_root(memory)
    run.waves["neg_001/w1"] = {"arm": ARM, "parent": (c, dec, res), "pending": {"neg_001_r1a"},
                               "done": [], "credit": True}
    run._resume_roots()
    assert not run.root_log
    run.waves.clear()
    run._resume_roots()          # without the open wave it is a strong root
    assert [w["root"] for w in run.root_log] == ["neg_001"]


def test_root_bar_is_the_decisions_own_sharpe_gate(memory, config, playbook):
    """A Power Pool root is judged against its own Sharpe gate (1.0), not the market's
    regular bar (BRAIN's LOW_SHARPE limit 1.58); bug seen in run rs20261204045846."""
    from alpha_research.schemas import GateResult
    run = make_run(memory, config, playbook)
    c = SimpleNamespace(region="USA", delay=1)
    res = SimpleNamespace(check_values={"LOW_SHARPE": {"value": 0.8, "limit": 1.58}})
    pp = SimpleNamespace(gate_results=[GateResult("sharpe", False, 0.8, 1.0, "")])
    assert run._root_bar(c, pp, res) == 1.0
    regular = SimpleNamespace(gate_results=[GateResult("brain:LOW_SHARPE", False, 0.8, 1.58, "")])
    assert run._root_bar(c, regular, res) == 1.58
    assert run._root_bar(c, None, res) == run._market_bar("USA", 1)
    # Sharpe 0.8 is strong under the Power Pool bar (>= 0.76 x 1.0), grid under 1.58
    assert ss.root_kind(cand(), result(0.8), 1.0, True, CFG)[0] == "strong"
    assert ss.root_kind(cand(), result(0.8), 1.58, True, CFG)[0] == "grid"

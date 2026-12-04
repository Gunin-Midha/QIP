"""Economic review of rule-built blends (blend_check.py, owner 2026-12-01): no blend of two
signals without an economic reason for each and for the pair; field-scan lineages get no
blends; the reviewer is never one of the strongest generator models."""
import dataclasses
import json
from datetime import date
from types import SimpleNamespace

from alpha_research import blend_check as bc
from alpha_research.compare import generator_strength
from alpha_research.llm import ScriptedLLMClient
from alpha_research.repair_agent import RepairOutcome, build_blend
from alpha_research.schemas import CandidateRecord

from test_feasibility import BASE, META, PARTNER, agent, result, store, sub_decision
from test_rescue_lessons import SPEC

CFG = bc.BlendCheckConfig(enabled=True)
MECH = ("The value-news part buys firms the market misprices after news; analysts raising "
        "estimates confirm the fundamentals improved, so the two agree only when the move is "
        "real.")


def cand(cid, expr, lever=None, parent=None, hyp="News tone beats value repricing."):
    return CandidateRecord(candidate_id=cid, expression=expr, region="USA",
                           universe="TOP3000", delay=1, decay=4, neutralization="SUBINDUSTRY",
                           truncation=0.08, start_date=date(2014, 1, 1),
                           end_date=date(2023, 12, 31), dataset="news1", lever=lever,
                           parent_id=parent, hypothesis=hyp)


def blends():
    expr = build_blend(BASE, PARTNER, SPEC)
    return [cand("p_r1a", expr, "breadth_blend", "p",
                 "[breadth partner=analyst7 items=eps weight=1] generic text"),
            cand("p_r1b", expr.replace("blend_a + blend_bf", "blend_a + 2 * blend_bf"),
                 "recipe_blend", "p", "[recipe x] generic text")]


def reply(*items):
    return json.dumps({"reviews": list(items)})


def test_review_keeps_only_reasoned_blends_and_writes_the_mechanism():
    llm = ScriptedLLMClient([reply({"index": 0, "keep": True, "mechanism": MECH},
                                   {"index": 1, "keep": False, "reason": "fits any pair"})])
    res = bc.review(llm, cand("p", BASE), blends(), META, SPEC, CFG, context="",
                    max_output=1000)
    assert [c.candidate_id for c in res.kept] == ["p_r1a"]
    h = res.kept[0].hypothesis
    assert h.startswith("[breadth partner=analyst7 items=eps weight=1]")   # tag kept first
    assert "News tone beats value repricing." in h and MECH in h and "generic text" not in h
    assert any("fits any pair" in n for n in res.notes)
    # the reviewer saw the partner's field descriptions
    assert "eps estimate revisions" in llm.calls[0]["user"]


def test_short_mechanism_no_reviewer_or_a_failed_call_drops_the_blends():
    short = ScriptedLLMClient([reply({"index": 0, "keep": True, "mechanism": "both work"},
                                     {"index": 1, "keep": True, "mechanism": MECH})])
    res = bc.review(short, cand("p", BASE), blends(), META, SPEC, CFG, context="",
                    max_output=1000)
    assert [c.candidate_id for c in res.kept] == ["p_r1b"]
    assert not bc.review(None, cand("p", BASE), blends(), META, SPEC, CFG, context="",
                         max_output=1000).kept
    bad = ScriptedLLMClient(["not json", "still not json"])
    res = bc.review(bad, cand("p", BASE), blends(), META, SPEC, CFG, context="",
                    max_output=1000)
    assert not res.kept and "unavailable" in res.notes[0]


def test_the_wave_drops_unreviewed_blends_and_keeps_other_fixes(memory):
    ra = agent(memory)
    ra.blend_check, ra.blend_checker = CFG, ScriptedLLMClient(
        [reply({"index": 0, "keep": False, "reason": "no reason for the pair"})])
    out = RepairOutcome("p")
    other = cand("p_r1c", BASE, "neutralize_statistical", "p")
    out.children = [blends()[0], other]
    ra._check_blends(cand("p", BASE), out)
    assert [c.candidate_id for c in out.children] == ["p_r1c"]
    assert out.llm_calls == 1


def _lineage(memory, root_lever):
    root = dataclasses.replace(cand("s1", BASE, lever=root_lever), hypothesis="[scan field=x]"
                               if root_lever else "News tone beats value repricing.")
    store(memory, root, result("s1", 1.7, sub=0.6, cutoff=0.88), sub_decision("s1", 0.6, 0.88))
    child = dataclasses.replace(cand("s1_r1a", BASE, "neutralize_statistical", "s1"),
                                neutralization="STATISTICAL", generation=1)
    r, d = result("s1_r1a", 1.9, sub=0.9, cutoff=0.99), sub_decision("s1_r1a", 0.9, 0.99)
    store(memory, child, r, d)
    return child, d, r


def test_a_field_scan_lineage_gets_no_blends(memory, tmp_path):
    from alpha_research.memory import MemoryStore
    other = MemoryStore(tmp_path / "other")
    child, d, r = _lineage(other, None)                 # a lineage with a hypothesis
    ra = agent(other)
    ra.breadth = __import__("alpha_research.breadth", fromlist=["x"]).BreadthConfig(
        enabled=True, max_distance=5.0)
    with_story = {c.lever for c in ra.repair_wave(child, d, r, size=4).children}
    blend_path = {"breadth_blend", "recipe_blend", "blend_other_dataset", "blend_plan",
                  "partner_alone"}
    assert with_story & blend_path                       # the rule would start a blend
    child, d, r = _lineage(memory, "field_scan")
    ra = agent(memory)
    ra.breadth = __import__("alpha_research.breadth", fromlist=["x"]).BreadthConfig(
        enabled=True, max_distance=5.0)
    assert ra._scan_lineage(child, memory.candidate_outcomes())
    rep = ra.repair_wave(child, d, r, size=4)
    assert not {c.lever for c in rep.children} & blend_path
    assert any("field-scan lineage" in n for n in rep.notes)


def test_reviewers_skip_the_strongest_generators():
    rows = []
    def alpha(model, sharpe):
        return {"candidate": SimpleNamespace(lever=None, model=model),
                "result": SimpleNamespace(status="complete", sharpe=sharpe, alt_stats={})}
    for i in range(20):
        rows += [alpha("gen-strong", 1.5 if i < 10 else 0.2),
                 alpha("gen-mid", 1.5 if i < 5 else 0.2),
                 alpha("gen-weak", 1.5 if i < 1 else 0.2)]
    rank = generator_strength(rows, strong_sharpe=1.25, min_alphas=20)
    assert [m for m, _, _ in rank] == ["gen-strong", "gen-mid", "gen-weak"]
    cfg = dataclasses.replace(CFG, exclude_top_generators=2)
    reviewers, top = bc.reviewer_models(cfg, ["gen-mid", "gen-weak", "critic-x"],
                                        ["gen-strong", "gen-mid", "gen-weak"], rank)
    assert top == ["gen-strong", "gen-mid"] and reviewers == ["gen-weak", "critic-x"]

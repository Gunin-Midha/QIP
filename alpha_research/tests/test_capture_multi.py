"""Multi-simulation capture (owner 2026-12-01): one POST /simulations with a list of
alphas; every raw reply is saved so the format can be read before the client supports it.
Fake transport only: no network."""
import json

from alpha_research.brain_api import (API_ROOT, BrainSession, capture_multi_simulation,
                                      simulation_payload)
from alpha_research.simulator import VirtualClock

from test_brain_api import ALPHA, FakeTransport, bcfg, ok  # noqa: F401


def session(routes):
    vc = VirtualClock()
    transport = FakeTransport(routes)
    return BrainSession(transport, "me@example.com", "pw", sleep=vc.sleep), transport, vc


def payloads(bcfg, candidate, n=2):
    return [simulation_payload(candidate(candidate_id=f"c{i}",
                                         expression=f"rank(-ts_delta(close, {i + 2}))"), bcfg)
            for i in range(n)]


def test_capture_follows_the_parent_and_its_children(tmp_path, bcfg, candidate):
    routes = {
        ("POST", "/simulations"): [ok(status=201, location=f"{API_ROOT}/simulations/P1",
                                      x_ratelimit_remaining=4990, set_cookie="secret=1")],
        ("GET", "/simulations/P1"): [ok({"progress": 0.4}, retry_after=3),
                                     ok({"id": "P1", "status": "COMPLETE",
                                         "children": ["K1", "K2"]})],
        ("GET", "/simulations/K1"): [ok({"id": "K1", "status": "COMPLETE", "alpha": "A1"})],
        ("GET", "/simulations/K2"): [ok({"progress": 0.9}, retry_after=2),
                                     ok({"id": "K2", "status": "COMPLETE", "alpha": "A2"})],
        ("GET", "/alphas/A1"): [ok(ALPHA)],
        ("GET", "/alphas/A2"): [ok(ALPHA)],
    }
    s, transport, vc = session(routes)
    out = tmp_path / "multi"
    summary = capture_multi_simulation(s, payloads(bcfg, candidate), out, sleep=vc.sleep,
                                       clock=vc.clock, log=lambda m: None)
    post = next(c for c in transport.calls if c["method"] == "POST" and c["path"] == "/simulations")
    assert isinstance(post["body"], list) and len(post["body"]) == 2     # one request, a list
    assert summary["accepted"] and summary["parent"] == "P1"
    assert summary["children"] == ["K1", "K2"] and summary["alphas"] == {"K1": "A1", "K2": "A2"}
    assert summary["quota_after_submit"]["remaining"] == 4990
    assert len(json.loads((out / "parent_polls.json").read_text())) == 2
    assert len(json.loads((out / "child_K2.json").read_text())) == 2
    assert (out / "alpha_A1.json").exists() and (out / "summary.json").exists()
    saved = (out / "submit.json").read_text()
    assert "set-cookie" not in saved and "secret" not in saved          # never the session
    assert 3.0 in vc.sleeps and 2.0 in vc.sleeps


def test_a_refused_multi_simulation_is_saved_as_it_is(tmp_path, bcfg, candidate):
    routes = {("POST", "/simulations"): [ok({"detail": "Multi simulation not allowed"},
                                            status=400)]}
    s, _, vc = session(routes)
    summary = capture_multi_simulation(s, payloads(bcfg, candidate, 3), tmp_path / "m",
                                       sleep=vc.sleep, clock=vc.clock, log=lambda m: None)
    assert not summary["accepted"] and summary["submit_status"] == 400
    assert "not allowed" in json.dumps(json.loads((tmp_path / "m" / "submit.json").read_text()))


def test_a_parent_without_children_is_noted(tmp_path, bcfg, candidate):
    routes = {("POST", "/simulations"): [ok(status=201, location=f"{API_ROOT}/simulations/P1")],
              ("GET", "/simulations/P1"): [ok({"id": "P1", "status": "ERROR",
                                                "message": "bad"})]}
    s, _, vc = session(routes)
    summary = capture_multi_simulation(s, payloads(bcfg, candidate), tmp_path / "m",
                                       sleep=vc.sleep, clock=vc.clock, log=lambda m: None)
    assert summary["accepted"] and summary["parent_status"] == "ERROR"
    assert any("no 'children'" in n for n in summary["notes"])

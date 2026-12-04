"""Parallel fetching of finished alphas (owner 2026-12-01): in run rs20261201142615 a new
alpha went to BRAIN only every 3-5 minutes, because fetching one finished alpha's results
and checks (up to a minute each for self-correlation and /check) held the whole batch.
Now a finished alpha's pieces are fetched at the same time, and the simulator polls each
alpha on its own thread, so the other alphas are decided and replaced meanwhile."""

import dataclasses
import threading
import time

import pytest

from alpha_research import brain_api
from alpha_research.brain_api import BrainSession, RealBrainClient, Response
from alpha_research.simulator import Simulator, VirtualClock

from test_brain_api import FakeTransport, bcfg, brain_routes, make_client, ok  # noqa: F401
from test_concurrency import SlowBrain, cands


class SlowTransport(FakeTransport):
    """FakeTransport whose listed paths take ``delay`` real seconds; records overlap."""

    def __init__(self, routes, slow, delay):
        super().__init__(routes)
        self.slow, self.delay = set(slow), delay
        self.lock = threading.Lock()
        self.now = self.most = 0

    def request(self, method, url, body, headers):
        path = url.split("worldquantbrain.com", 1)[-1].split("?", 1)[0]
        if path not in self.slow:
            with self.lock:
                return super().request(method, url, body, headers)
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(self.delay)
        with self.lock:
            self.now -= 1
            return super().request(method, url, body, headers)


def slow_client(bcfg, parallel):
    routes = brain_routes({("GET", "/alphas/A1/check"): [ok({"is": {"checks": []}})]})
    transport = SlowTransport(routes, {"/alphas/A1/check", "/alphas/A1/correlations/self"}, 0.3)
    vc = VirtualClock()
    session = BrainSession(transport, "me@example.com", "pw", sleep=vc.sleep)
    return RealBrainClient(session, dataclasses.replace(bcfg, parallel_fetch=parallel)), transport


def finish(client):
    for _ in range(5):
        raw = client.poll("sim1")
        if raw.get("status") != "running":
            return raw


def test_a_finished_alphas_pieces_are_fetched_at_the_same_time(bcfg):
    client, transport = slow_client(bcfg, parallel=True)
    t = time.monotonic()
    raw = finish(client)
    assert transport.most == 2                     # check and self-correlation overlapped
    assert time.monotonic() - t < 0.55             # not 2 x 0.3 s
    seq_client, seq_transport = slow_client(bcfg, parallel=False)
    seq = finish(seq_client)
    assert seq_transport.most == 1
    # the same result and notes, in the same order, either way
    assert raw == seq


def test_a_failed_required_piece_still_raises(bcfg):
    routes = brain_routes({("GET", "/simulations/sim1"): [ok({"id": "sim1", "status": "COMPLETE",
                                                             "alpha": "A1"})],
                           ("GET", "/alphas/A1"): [ConnectionError("dropped")]})
    client, _, _ = make_client(routes, bcfg)
    with pytest.raises(ConnectionError):
        client.poll("sim1")


class ThreadedBrain(SlowBrain):
    concurrent_polls = True


def test_concurrent_polls_give_the_same_results(memory, make_config, candidate):
    brain = ThreadedBrain(polls=3, sharpe={f"c{i}": float(i) for i in range(5)},
                          retryable={"c2"})
    vc = VirtualClock()
    s = Simulator(brain, memory, make_config(simulator__max_concurrent=3),
                  sleep=vc.sleep, clock=vc.clock)
    results = s.run_many(cands(candidate, 5))
    assert [r.candidate_id for r in results] == [f"c{i}" for i in range(5)]
    assert [r.sharpe for r in results] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert brain.max_active == 3 and all(r.status == "complete" for r in results)
    assert brain.submits.count("c2") == 2          # BRAIN's error: submitted once more
    assert "retried once" in results[2].notes[0]


class BlockedFetch:
    """Two alphas: ``slow`` finishes first but its fetch waits until ``fast`` was decided,
    which only happens if the simulator polls ``fast`` while ``slow`` is still fetching."""
    concurrent_polls = True

    def __init__(self):
        self.on_ready = None
        self.owner, self.fast_polls = {}, 0
        self.fast_decided = threading.Event()
        self.ready = []

    def submit(self, c):
        sim = f"sim_{c.candidate_id}"
        self.owner[sim] = c.candidate_id
        return sim

    def poll(self, sim):
        if self.owner[sim] == "slow":
            if self.on_ready is not None:
                self.on_ready(sim)
            assert self.fast_decided.wait(5), "the fast alpha was never polled meanwhile"
            return {"status": "complete", "units": "fraction", "sharpe": 1.0,
                    "fitness": 0.5, "turnover": 0.2}
        self.fast_polls += 1
        if self.fast_polls < 3:
            return {"status": "running", "retry_after": 0.01}
        return {"status": "complete", "units": "fraction", "sharpe": 2.0,
                "fitness": 0.5, "turnover": 0.2}


def test_one_slow_fetch_does_not_hold_the_others(memory, make_config, candidate):
    brain = BlockedFetch()
    order, ready = [], []

    def on_result(c, r):
        order.append(c.candidate_id)
        if c.candidate_id == "fast":
            brain.fast_decided.set()

    s = Simulator(brain, memory, make_config(simulator__max_concurrent=2))
    results = s.run_many([candidate(candidate_id="slow"),
                          candidate(candidate_id="fast", expression="rank(-ts_delta(close, 9))")],
                         on_result=on_result, on_ready=ready.append)
    assert order == ["fast", "slow"]
    assert [r.sharpe for r in results] == [1.0, 2.0]
    assert ready == ["slow"]                       # announced on the main thread, by candidate id
    assert brain.on_ready is None


def test_parallel_calls_log_in_again_only_once(bcfg):
    class Expired(FakeTransport):
        def __init__(self):
            super().__init__({("GET", "/x"): [ok({})]})
            self.logins, self.gate = 0, threading.Barrier(3)
            self.lock = threading.Lock()

        def request(self, method, url, body, headers):
            if method == "POST":
                with self.lock:
                    self.logins += 1
                return ok(status=201)
            if self.logins == 0:
                self.gate.wait(2)                  # all three see the expired session
                return Response(401, {}, b"")
            return ok({})

    transport = Expired()
    session = BrainSession(transport, "me@example.com", "pw")
    session.authenticated = True                   # a saved session BRAIN no longer accepts
    threads = [threading.Thread(target=session.request, args=("GET", "/x")) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert transport.logins == 1


def test_parallel_fetch_is_on_in_the_main_config_and_can_be_turned_off(bcfg):
    assert bcfg.parallel_fetch is True
    cfg = brain_api.brain_config_from_dict({"settings": {"language": "FASTEXPR"},
                                            "parallel_fetch": False})
    assert cfg.parallel_fetch is False
    client, _, _ = make_client(brain_routes(), dataclasses.replace(bcfg, parallel_fetch=False))
    assert client.concurrent_polls is False


class FetchHoldsSlot:
    """One slot. The first alpha finishes on BRAIN, and its fetch waits until the second
    alpha was submitted: that only happens if a finished alpha stops holding its slot."""
    concurrent_polls = True

    def __init__(self):
        self.on_ready = None
        self.submits = []
        self.second_submitted = threading.Event()
        self.on_brain = self.most_on_brain = 0

    def submit(self, c):
        self.submits.append(c.candidate_id)
        self.on_brain += 1
        self.most_on_brain = max(self.most_on_brain, self.on_brain)
        if len(self.submits) == 2:
            self.second_submitted.set()
        return f"sim_{c.candidate_id}"

    def poll(self, sim):
        self.on_brain -= 1                         # BRAIN finished it
        if self.on_ready is not None:
            self.on_ready(sim)
        if sim == "sim_first":
            assert self.second_submitted.wait(5), "the slot was held during the fetch"
        return {"status": "complete", "units": "fraction", "sharpe": 1.0,
                "fitness": 0.5, "turnover": 0.2}


def test_a_finished_alpha_frees_its_slot_while_its_results_are_fetched(memory, make_config,
                                                                         candidate):
    brain = FetchHoldsSlot()
    s = Simulator(brain, memory, make_config(simulator__max_concurrent=1))
    results = s.run_many([candidate(candidate_id="first"),
                          candidate(candidate_id="second",
                                    expression="rank(-ts_delta(close, 9))")])
    assert [r.status for r in results] == ["complete", "complete"]
    assert brain.submits == ["first", "second"] and brain.most_on_brain == 1
    assert brain.on_ready is None

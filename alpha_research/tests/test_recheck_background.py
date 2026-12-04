"""Run rs20261201161420 (2026-12-01): rechecking 6 alphas still waiting on BRAIN's
PROD_CORRELATION took ~13 minutes a pass on the run's main thread, repeated every two
rounds, while finished alphas went undecided; and with every generator model out of
calls the run kept opening empty rounds while 35 field scans waited. Fixes: rechecks
poll in parallel (in the background during a batch), skip alphas rechecked within
``repair.recheck_min_minutes``, and no round opens with no live arm and no repair."""
import dataclasses
import threading
import time

from alpha_research.schemas import DecisionRecord, ResultRecord

from test_recheck import PENDING_NOTES, make, raw
from test_research import AGENTS, make_run


class SlowChecks:
    """Every poll takes ``delay`` real seconds (BRAIN's /check wait); counts overlap."""
    concurrent_polls = True

    def __init__(self, answer, delay=0.2):
        self.answer, self.delay = answer, delay
        self.lock = threading.Lock()
        self.now = self.most = self.polls = 0
        self.on_ready = None

    def submit(self, c):
        return f"sim_{c.candidate_id}"

    def poll(self, sim_id):
        with self.lock:
            self.now += 1
            self.polls += 1
            self.most = max(self.most, self.now)
        time.sleep(self.delay)
        with self.lock:
            self.now -= 1
        return self.answer


def pending_alphas(memory, candidate, n):
    for i in range(n):
        c = candidate(candidate_id=f"p{i}", expression=f"rank(-ts_delta(close, {i + 2}))")
        memory.put_candidate(c)
        memory.put_result(ResultRecord(f"p{i}", "complete", sharpe=3.0, fitness=3.0,
                                       brain_sim_id=f"sim_p{i}", notes=list(PENDING_NOTES)))
        memory.put_decision(DecisionRecord(f"p{i}", "pending", "none", [], []))


def test_a_recheck_polls_all_pending_alphas_at_once(config, playbook, memory, candidate):
    pending_alphas(memory, candidate, 5)
    client = SlowChecks(raw(None, {"LOW_SHARPE": True}, PENDING_NOTES), delay=0.2)
    t = time.monotonic()
    outs, still = make(config, playbook, memory, client).recheck_pending()
    assert sorted(still) == [f"p{i}" for i in range(5)] and outs == []
    assert client.most == 5 and time.monotonic() - t < 0.6      # not 5 x 0.2 s


def test_mid_run_recheck_runs_in_the_background_and_waits_an_hour(config, playbook, memory,
                                                                    candidate):
    pending_alphas(memory, candidate, 3)
    agents = dataclasses.replace(AGENTS, recheck_min_minutes=60.0)
    run = make_run(memory, config, playbook, agents=agents)
    client = SlowChecks(raw(None, {"LOW_SHARPE": True}, PENDING_NOTES), delay=0.3)
    run.client = client
    run.pipeline.simulator.client = client
    t = time.monotonic()
    run._start_background_recheck()
    assert time.monotonic() - t < 0.2               # returned at once: polls in the background
    assert run._recheck_job is not None
    run._drain_rechecks(wait=5)
    assert run._recheck_job is None and client.polls == 3
    # within the hour nothing is asked again
    run._start_background_recheck()
    assert run._recheck_job is None and client.polls == 3


def test_no_round_opens_when_no_model_is_up_and_no_repair_waits(memory, config, playbook):
    agents = dataclasses.replace(AGENTS, continuous=True)
    run = make_run(memory, config, playbook, agents=agents)
    run.max_rounds, run.current_round = 6, 2
    for m in run.models.generator:
        run.counter.down[m] = "free daily limit used"
    assert not run._live_arms()
    assert run._advance_round() is False and run.current_round == 2

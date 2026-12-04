"""Continuous flow (director.continuous, owner 2026-12-01): when a freed BRAIN slot finds the
round's new alphas all sent, the next round opens inside the running batch, so a decided
alpha's slot is refilled at once. Compared with round mode on the same fake BRAIN, whose
alphas take different times."""
import dataclasses
import hashlib

from alpha_research.research import Budget, ResearchRun
from alpha_research.simulator import VirtualClock

from test_research import AGENTS, GEN_CONFIG, SPEC, RouterLLM, StubBrain, plans


class SlowBrain(StubBrain):
    """Each alpha runs 1-8 polls of 60 s (by its id) before its fixture result; submission
    and finish times are recorded on the virtual clock."""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.left, self.span, self.sim_of = clock, {}, {}, {}

    def submit(self, c):
        sim = super().submit(c)
        n = int(hashlib.sha1(c.candidate_id.encode()).hexdigest(), 16) % 8 + 1
        self.left[sim], self.sim_of[sim] = n, c.candidate_id
        self.span[c.candidate_id] = [self.clock(), None]
        return sim

    def poll(self, sim_id):
        if self.left.get(sim_id, 0) > 0:
            self.left[sim_id] -= 1
            return {"status": "running", "retry_after": 60}
        out = super().poll(sim_id)
        span = self.span[self.sim_of[sim_id]]
        if span[1] is None:
            span[1] = self.clock()
        return out


def run_mode(memory, make_config, playbook, continuous: bool, rounds: int = 4):
    config = make_config(simulator__max_concurrent=4)
    vc = VirtualClock()
    brain = SlowBrain(vc.clock)
    agents = dataclasses.replace(AGENTS, continuous=continuous)
    run = ResearchRun(plans(), agents, Budget(max_simulations=16, per_round=4,
                                              max_llm_calls=200),
                      llm_factory=lambda m, r=RouterLLM(): r, client=brain, config=config,
                      playbook=playbook, spec=SPEC, generator_config=GEN_CONFIG,
                      memory=memory, seed=0, sleep=vc.sleep, clock=vc.clock, run_id="rs1")
    report = run.run(rounds)
    return report, brain, vc


def busy(brain) -> float:
    """Mean alphas on BRAIN from the first submission to the last finish."""
    spans = [(a, b) for a, b in brain.span.values() if b is not None]
    start, end = min(a for a, _ in spans), max(b for _, b in spans)
    return sum(b - a for a, b in spans) / (end - start) if end > start else 0.0


def test_continuous_flow_keeps_brain_fuller_than_rounds(memory, make_config, playbook,
                                                         tmp_path):
    from alpha_research.memory import MemoryStore
    rounds_report, rounds_brain, rounds_clock = run_mode(
        MemoryStore(tmp_path / "rounds"), make_config, playbook, continuous=False)
    cont_report, cont_brain, cont_clock = run_mode(memory, make_config, playbook,
                                                   continuous=True)
    # rounds opened inside a running batch
    opened = [e for e in cont_report["rounds"] if e.get("opened_mid_batch")]
    assert opened
    # budget and rounds respected in both modes
    for rep in (rounds_report, cont_report):
        assert rep["simulations_used"] <= 16
        assert len(rep["rounds"]) <= 4
    # BRAIN stays fuller, and the same work takes no longer
    assert busy(cont_brain) > busy(rounds_brain)
    assert cont_clock.clock() <= rounds_clock.clock()


def test_round_mode_is_unchanged_when_continuous_is_off(memory, make_config, playbook):
    report, _, _ = run_mode(memory, make_config, playbook, continuous=False)
    assert not any(e.get("opened_mid_batch") for e in report["rounds"])
    assert [e["round"] for e in report["rounds"]] == sorted(e["round"]
                                                            for e in report["rounds"])


def test_continuous_rounds_are_numbered_in_order_and_stop_at_the_limit(memory, make_config,
                                                                        playbook):
    report, _, _ = run_mode(memory, make_config, playbook, continuous=True, rounds=3)
    nums = [e["round"] for e in report["rounds"]]
    assert nums == sorted(nums) and len(set(nums)) == len(nums) and max(nums) <= 3

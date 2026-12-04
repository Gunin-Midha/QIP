"""BRAIN's maxTrade setting on candidates and the Power Pool shape check (2026-12-02)."""

import json

import pytest

from alpha_research import cli
from alpha_research.brain_api import load_brain_config, simulation_payload, translate
from alpha_research.fastexpr import FastExprSpec, power_pool_shape
from alpha_research.memory import MemoryStore
from alpha_research.schemas import SchemaError, experiment_hash

SPEC = FastExprSpec.load("config/fastexpr.yaml")


# --------------------------------------------------------------------------- max_trade

def test_max_trade_is_sent_only_when_set(candidate):
    cfg = load_brain_config("config/brain.yaml")
    assert "maxTrade" not in simulation_payload(candidate(), cfg)["settings"]
    on = simulation_payload(candidate(region="ASI", universe="MINVOL1M", neutralization="SLOW",
                                      max_trade="ON"), cfg)
    assert on["settings"]["maxTrade"] == "ON"


def test_max_trade_changes_the_hash_only_when_set(candidate):
    plain = candidate()
    assert "max_trade" not in plain.to_dict()          # stored payloads stay as before
    assert experiment_hash(candidate(max_trade="ON")) != experiment_hash(plain)
    assert experiment_hash(candidate(max_trade="OFF")) != experiment_hash(candidate(max_trade="ON"))
    assert candidate(max_trade="ON").to_dict()["max_trade"] == "ON"


def test_max_trade_value_is_checked(candidate):
    with pytest.raises(SchemaError):
        candidate(max_trade="YES").validate()
    candidate(max_trade="OFF").validate()


def test_a_candidate_stored_before_max_trade_can_be_stored_again(tmp_path, candidate):
    mem = MemoryStore(tmp_path / "data")
    try:
        c = candidate()
        old = {k: v for k, v in c.to_dict().items()}     # what an old row holds
        mem.conn.execute("INSERT INTO candidates (candidate_id, expression_hash, family, "
                         "parent_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                         (c.candidate_id, experiment_hash(c), c.family, c.parent_id,
                          json.dumps(old, sort_keys=True), "2026-11-01T00:00:00+00:00"))
        mem.put_candidate(c)                              # identical: no error
    finally:
        mem.close()


def test_translate_notes_the_max_trade_brain_used():
    sim = {"id": "s1", "status": "COMPLETE", "alpha": "a1"}
    alpha = {"id": "a1", "settings": {"maxTrade": "ON", "startDate": "2014-01-01",
                                      "endDate": "2023-12-31"},
             "is": {"sharpe": 1.2, "fitness": 0.8, "turnover": 0.2, "returns": 0.05,
                    "drawdown": 0.04, "margin": 0.0005, "checks": []}}
    raw = translate(sim, alpha)
    assert "brain_max_trade: ON" in raw["notes"]


# --------------------------------------------------------------------------- shape

def test_shape_counts_operators_and_fields_as_brain_documents():
    s = power_pool_shape("group_rank(ts_delta(ts_zscore(ebit / assets, 252), 252), country)",
                         SPEC)
    assert s.operators == 4 and s.data_fields == ("assets", "ebit") and s.ok


def test_backfills_are_not_counted_but_their_arguments_are():
    s = power_pool_shape("group_rank(ts_backfill(ts_mean(x, 5), 63), industry) + "
                         "group_backfill(y, industry, 21)", SPEC)
    # group_rank, ts_mean, + ; ts_backfill and group_backfill exempt
    assert s.operators == 3 and s.ok


def test_repeats_count_and_the_limit_is_enforced():
    expr = "rank(rank(rank(rank(rank(rank(rank(rank(rank(close)))))))))"
    s = power_pool_shape(expr, SPEC)
    assert s.operators == 9 and not s.ok and "Power Pool allows 8" in s.problems[0]


def test_grouping_fields_including_currency_do_not_count_as_data_fields():
    s = power_pool_shape("group_rank(a + b + c, currency)", SPEC)
    assert s.data_fields == ("a", "b", "c") and s.ok
    s = power_pool_shape("group_rank(a + b + c + d, sector)", SPEC)
    assert not s.ok and "4 data fields" in s.problems[0]


def test_price_fields_count_as_data_fields():
    s = power_pool_shape("rank((vwap - close) / vwap) * rank(x) * rank(y)", SPEC)
    assert set(s.data_fields) == {"vwap", "close", "x", "y"} and not s.ok


def test_validator_errors_make_it_ineligible():
    s = power_pool_shape("rank(close", SPEC)
    assert s.operators is None and not s.ok


def test_cli_shape_reports_each_candidate(tmp_path, capsys):
    rows = [dict(candidate_id="p1", region="ASI", universe="MINVOL1M", delay=1, decay=4,
                 neutralization="SLOW", truncation=0.08, start_date="2014-01-01",
                 end_date="2023-12-31", max_trade="ON",
                 expression="group_rank(ts_zscore(ebit / assets, 252), country)",
                 hypothesis=("Idea: improving operating profit is re-rated over months. "
                             "Rationale for data used: ebit and assets share a currency. "
                             "Rationale for operators used: a yearly z-score, ranked by country.")),
            dict(candidate_id="p2", region="ASI", universe="MINVOL1M", delay=1, decay=4,
                 neutralization="SLOW", truncation=0.08, start_date="2014-01-01",
                 end_date="2023-12-31", expression="rank(a + b + c + d)", hypothesis="short")]
    f = tmp_path / "c.json"
    f.write_text(json.dumps(rows))
    code = cli.main(["power-pool", "--shape", str(f)])
    out = capsys.readouterr().out
    assert code == cli.EXIT_SCHEMA
    assert "p1 | ASI MINVOL1M D1 max_trade ON | 3 operators, 2 data fields" in out and "| ok" in out
    assert "p2" in out and "4 data fields" in out and "description has 5 characters" in out
    assert "1 of 2 fit" in out

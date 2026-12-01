"""The dashboard's Pipeline tab (owner 2026-12-01): one entry per stage of the research
pipeline, with the numbers that show how that stage is doing. Read-only, no network
(``dashboard.py`` serves it).

Method
1. Sources: the cached rows of ``DashboardData`` (candidates, latest result and decision per
   alpha), the run reports (``<data dir>/rs*.json``, the parts each stage needs, cached per
   file change) and small memory tables read on request (critic reviews, lessons, arm
   designs, submission times, decision gates, non-complete result notes).
2. Time range: ``days`` keeps alphas simulated, rows written and runs started in the last
   ``days`` days (None = everything).
3. "Fresh" alphas are as first written (no repair; a Critic revision of an alpha never
   stored counts), as in ``DashboardData.models``. A repair child's change is child minus
   parent, both complete.
4. Each stage gets a health colour from one number named in ``health_why``. These are
   display rules only: they never change a decision and are not policy thresholds.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from .dashboard_data import _r, run_time
from .schemas import NO_REGULAR_SIMULATION

# levers whose change a model writes; the rest are rules (mechanical rewrites)
MODEL_LEVERS = {"blend_other_dataset", "model_repair", "restore_recent_performance",
                "differentiate_from_production", "reweight_legs", "restrict_to_liquid_fields",
                "blend_plan", "partner_alone"}
BLEND_LEVERS = ["blend_plan", "partner_alone", "breadth_blend", "recipe_blend",
                "blend_other_dataset", "leg_alone", "reweight_legs", "drop_weak_legs"]

# display-only health bands (see the module docstring)
GOOD_ABS_SHARPE, WARN_ABS_SHARPE = 0.8, 0.5


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return _r(statistics.mean(xs), 2) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return _r(statistics.median(xs), 3) if xs else None


def _share(n, d):
    return _r(n / d, 3) if d else None


def _band(v, good, warn, higher=True):
    if v is None:
        return "none"
    if not higher:
        v, good, warn = -v, -good, -warn
    return "good" if v >= good else "warn" if v >= warn else "bad"


def _tile(label, value, sub="", tone=""):
    return {"label": label, "value": value, "sub": sub, "tone": tone}


def _abs_sharpe(rows):
    return [abs(r["sharpe"]) for r in rows if r.get("sharpe") is not None]


class PipelineView:
    """Builds the Pipeline tab from a ``DashboardData`` (method above)."""

    def __init__(self, data):
        self.data = data
        self.reports: dict[str, tuple[float, dict]] = {}

    # ------------------------------------------------------------------ inputs

    def _report(self, path) -> dict:
        mtime = path.stat().st_mtime
        hit = self.reports.get(path.name)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            r = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        rounds = []
        for rd in r.get("rounds") or []:
            arms = [{k: a.get(k) for k in ("arm", "slots", "generated", "generator_rejected",
                                            "generation_error", "prefilter_dropped", "critic",
                                            "critic_dropped", "revised", "repairs_taken",
                                            "refill")}
                    for a in rd.get("arms") or []]
            rounds.append({"round": rd.get("round"), "arms": arms,
                           "slots": sum(v for v in (rd.get("allocation") or {}).values()
                                        if isinstance(v, int)),
                           "refills": sum(sum(x.values()) for x in rd.get("refills") or []
                                          if isinstance(x, dict)),
                           "evolution": rd.get("evolution")})
        keep = {k: r.get(k) for k in (
            "run_id", "model_calls_by_model", "models_down", "too_large_calls", "empty_replies",
            "rate_limit_pauses", "generator_field_cap", "generator_no_fit", "prompt_tokens",
            "recovered_results", "cancelled_stuck", "resumed_repairs", "repair_waves",
            "overfitting_flags", "blend_flags", "generation_quality", "lessons", "arms",
            "power_pool_candidates", "dropped_on_stop", "empty_retries", "regions_this_run")}
        keep["rounds"] = rounds
        if isinstance(keep.get("lessons"), dict):
            keep["lessons"] = {k: keep["lessons"].get(k) for k in ("written", "source", "notes")}
        self.reports[path.name] = (mtime, keep)
        return keep

    def _runs(self, since: str | None) -> list[dict]:
        out = []
        for p in sorted(self.data.data_dir.glob("rs*.json")):
            rep = self._report(p)
            rid = rep.get("run_id") or ""
            start = run_time(rid) or ""
            if rid and (since is None or start >= since):
                out.append(rep)
        out.sort(key=lambda x: x["run_id"])
        return out

    def _query(self, sql: str, args=()) -> list[tuple]:
        if not self.data.db.exists():
            return []
        con = self.data._connect()
        try:
            return con.execute(sql, args).fetchall()
        except Exception:   # a table that does not exist yet (older memory)
            return []
        finally:
            con.close()

    # ------------------------------------------------------------------ build

    def build(self, days: float | None = None) -> dict:
        d = self.data
        d.refresh()
        since = None
        if days:
            since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
                timespec="seconds")
        rows = [r for r in d._simulated() if since is None or (r.get("simulated_at") or "") >= since]
        by_id = {r["candidate_id"]: r for r in d._simulated()}
        fresh = [r for r in rows if r["status"] == "complete" and (
            (not r.get("lever") and not r.get("parent_id"))
            or (r.get("lever") == "critic_revision" and r.get("parent_id") not in d.cands))]
        runs = self._runs(since)
        ctx = {"since": since, "rows": rows, "by_id": by_id, "fresh": fresh, "runs": runs}
        stages = [self._designer(ctx), self._director(ctx), self._strategy(ctx),
                  self._generator(ctx), self._prefilter(ctx), self._critic(ctx),
                  self._simulator(ctx), self._evaluator(ctx), self._auditor(ctx),
                  self._repair(ctx), self._blend(ctx), self._pool(ctx), self._lessons(ctx),
                  self._models(ctx), self._memory(ctx)]
        gen_total = sum(a.get("generated") or 0 for run in runs for rd in run["rounds"]
                        for a in rd["arms"])
        dropped = sum(len(a.get("prefilter_dropped") or []) for run in runs
                      for rd in run["rounds"] for a in rd["arms"])
        children = [r for r in rows if r.get("lever") and r["lever"] != "critic_revision"]
        flows = {"generated": gen_total, "prefilter_dropped": dropped,
                 "simulated": len(rows), "fresh": len(fresh),
                 "accept": sum(1 for r in rows if r.get("decision") == "accept"),
                 "repair": sum(1 for r in rows if r.get("decision") == "repair"),
                 "reject": sum(1 for r in rows if r.get("decision") == "reject"),
                 "repair_children": len(children),
                 "pool": len(d.pool()["pool"]), "runs": len(runs)}
        return {"stages": stages, "flows": flows, "since": since, "days": days}

    # ------------------------------------------------------------------ stages

    def _designer(self, ctx) -> dict:
        designs = []
        for batch, region, delay, ds, payload, created in self._query(
                "SELECT batch_id, region, delay, dataset, payload_json, created_at "
                "FROM arm_designs ORDER BY id"):
            if ctx["since"] and created < ctx["since"]:
                continue
            p = json.loads(payload or "{}")
            designs.append({"batch": batch, "region": region, "delay": delay, "dataset": ds,
                            "category": p.get("category"), "why": p.get("why") or "",
                            "score": p.get("score"), "created": created,
                            "brain_alphas": (p.get("facts") or {}).get("brain_alphas")})
        fresh = ctx["fresh"]
        for x in designs:
            mine = [r for r in fresh if r["region"] == x["region"] and r["dataset"] == x["dataset"]
                    and (r.get("simulated_at") or "") >= x["created"]]
            s = _abs_sharpe(mine)
            x.update(alphas=len(mine), mean_abs_sharpe=_mean(s),
                     best_sharpe=max((r["sharpe"] for r in mine if r.get("sharpe") is not None),
                                     key=abs, default=None))
        kinds = Counter(x["why"].split(":")[0] or "?" for x in designs)
        outcome = [x for x in designs if x["alphas"]]
        all_s = [abs(r["sharpe"]) for x in outcome for r in fresh
                 if r["region"] == x["region"] and r["dataset"] == x["dataset"]
                 and r.get("sharpe") is not None and (r.get("simulated_at") or "") >= x["created"]]
        by_kind = defaultdict(list)
        for x in outcome:
            by_kind[x["why"].split(":")[0] or "?"].append(x["mean_abs_sharpe"])
        m = _mean(all_s)
        return {
            "id": "designer", "name": "Arm Designer", "group": "plan",
            "role": "Chooses the datasets (arms) each market's new alphas are written on, by BRAIN "
                    "usage, value score, our evidence and novelty; one exploration arm per batch.",
            "headline": [f"{len(designs)} arms designed",
                         f"|Sharpe| {m if m is not None else '–'} on them"],
            "health": _band(m, GOOD_ABS_SHARPE, WARN_ABS_SHARPE),
            "health_why": "mean |Sharpe| of fresh alphas on designed datasets "
                          f"(green >= {GOOD_ABS_SHARPE}, yellow >= {WARN_ABS_SHARPE})",
            "tiles": [_tile("Arms designed", len(designs),
                            f"{len({x['batch'] for x in designs})} batches"),
                      _tile("Arms with alphas", len(outcome)),
                      _tile("Mean |Sharpe| on them", m if m is not None else "–", tone="sharpe"),
                      _tile("Markets", len({x['region'] for x in designs}))],
            "bars": [{"title": "Mean |Sharpe| of fresh alphas by why the arm was chosen",
                      "fmt": "num2", "rows": [{"label": k, "value": _mean(v) or 0}
                                              for k, v in sorted(by_kind.items())]},
                     {"title": "Arms by reason", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in kinds.most_common()]}],
            "tables": [{"title": "Latest designed arms", "cols": [
                ("created", "Designed", "time"), ("region", "Region", ""),
                ("dataset", "Dataset", "mono"), ("category", "Category", ""),
                ("why", "Why", "wrap"), ("brain_alphas", "BRAIN alphas", "int"),
                ("alphas", "Our alphas since", "int"), ("mean_abs_sharpe", "Mean |S|", "num2"),
                ("best_sharpe", "Best", "sharpe")],
                "rows": list(reversed(designs))[:40]}],
        }

    def _director(self, ctx) -> dict:
        runs, rows = ctx["runs"], ctx["rows"]
        slots = sum(rd["slots"] for run in runs for rd in run["rounds"])
        refills = sum(rd["refills"] for run in runs for rd in run["rounds"])
        nrounds = sum(len(run["rounds"]) for run in runs)
        regions = defaultdict(lambda: {"simulations": 0, "fresh": 0, "accept": 0, "repair": 0,
                                       "abs": []})
        for r in rows:
            g = regions[r["region"] or "?"]
            g["simulations"] += 1
            if r.get("decision") in ("accept", "repair"):
                g[r["decision"]] += 1
        for r in ctx["fresh"]:
            g = regions[r["region"] or "?"]
            g["fresh"] += 1
            if r.get("sharpe") is not None:
                g["abs"].append(abs(r["sharpe"]))
        # regions BRAIN refuses regular alphas in (ALL) are not part of the rotation
        sims = [g["simulations"] for k, g in regions.items() if k not in NO_REGULAR_SIMULATION]
        balance = _r(min(sims) / max(sims), 2) if sims and max(sims) else None
        latest = runs[-1].get("arms") if runs else None
        arm_rows = []
        for name, a in (latest or {}).items():
            if a.get("accepted") or a.get("not_accepted"):
                arm_rows.append({"arm": name, "accepted": a.get("accepted"),
                                 "not_accepted": a.get("not_accepted"),
                                 "pass_rate": a.get("posterior_pass_rate")})
        arm_rows.sort(key=lambda x: -(x["pass_rate"] or 0))
        reg_rows = [{"region": k, "simulations": g["simulations"], "fresh": g["fresh"],
                     "repair": g["repair"], "accept": g["accept"],
                     "mean_abs_sharpe": _mean(g["abs"])}
                    for k, g in sorted(regions.items(), key=lambda kv: -kv[1]["simulations"])]
        return {
            "id": "director", "name": "Director", "group": "plan",
            "role": "Thompson-sampling bandit over arms: rotates 3 regions per run, gives each "
                    "round's slots to arms by their pass-rate posterior, with floors for "
                    "evidence arms and refills when slots go unused.",
            "headline": [f"{slots} slots in {nrounds} rounds",
                         f"region balance {balance if balance is not None else '–'}"],
            "health": _band(balance, 0.7, 0.4),
            "health_why": "simulations of the least-simulated region / the most-simulated, region "
                          "ALL left out (green >= 0.7, yellow >= 0.4)",
            "tiles": [_tile("Runs", len(runs)), _tile("Rounds", nrounds),
                      _tile("Slots allocated", slots), _tile("Refilled slots", refills,
                                                             "slots given back in a round"),
                      _tile("Region balance", balance if balance is not None else "–",
                            "min / max simulations")],
            "bars": [{"title": "Simulations by region", "fmt": "int",
                      "rows": [{"label": x["region"], "value": x["simulations"]}
                               for x in reg_rows]}],
            "tables": [{"title": "Regions", "cols": [
                ("region", "Region", ""), ("simulations", "Simulated", "int"),
                ("fresh", "Fresh alphas", "int"), ("mean_abs_sharpe", "Fresh mean |S|", "num2"),
                ("repair", "Repair", "int"), ("accept", "Accept", "int")], "rows": reg_rows},
                {"title": "Arms in the latest run by posterior pass rate", "cols": [
                    ("arm", "Arm", "mono"), ("accepted", "Accepted", "int"),
                    ("not_accepted", "Not accepted", "int"), ("pass_rate", "Pass rate", "pct")],
                 "rows": arm_rows[:30]}],
        }

    def _strategy(self, ctx) -> dict:
        evos = []
        for run in ctx["runs"]:
            for rd in run["rounds"]:
                e = rd.get("evolution")
                if isinstance(e, dict):
                    evos.append({"run": run["run_id"], "round": rd["round"],
                                 "prompt_version": e.get("prompt_version"),
                                 "source": e.get("source"),
                                 "guidance": " ".join(str(e.get("guidance") or "").split())[:300]})
        d = self.data
        evo_rows, base_rows = [], []
        for r in ctx["fresh"]:
            pv = (d.cands.get(r["candidate_id"]) or {}).get("prompt_version") or ""
            (evo_rows if "+evo" in pv else base_rows).append(r)
        me, mb = _mean(_abs_sharpe(evo_rows)), _mean(_abs_sharpe(base_rows))
        lift = _r(me - mb, 2) if me is not None and mb is not None else None
        src = Counter(e["source"] or "?" for e in evos)
        return {
            "id": "strategy", "name": "Strategy Evolution", "group": "plan",
            "role": "Every few rounds reads memory and writes new guidance and hypotheses "
                    "(a new prompt version); evolved arms replace their parents.",
            "headline": [f"{len(evos)} evolutions",
                         f"lift {('+' if (lift or 0) > 0 else '') + str(lift) if lift is not None else '–'} |S|"],
            "health": _band(lift, 0.0, -0.1),
            "health_why": "mean |Sharpe| of fresh alphas under evolved prompts minus base prompts "
                          "(green >= 0, yellow >= -0.1)",
            "tiles": [_tile("Evolutions", len(evos), ", ".join(f"{k} {v}" for k, v in src.items())),
                      _tile("Alphas on evolved prompts", len(evo_rows)),
                      _tile("Mean |S| evolved", me if me is not None else "–", tone="sharpe"),
                      _tile("Mean |S| base", mb if mb is not None else "–", tone="sharpe")],
            "bars": [],
            "tables": [{"title": "Evolutions", "cols": [
                ("run", "Run", "mono"), ("round", "Round", "int"),
                ("prompt_version", "Prompt", "mono"), ("source", "Source", ""),
                ("guidance", "Guidance (start)", "wrap")], "rows": list(reversed(evos))[:30]}],
        }

    def _generator(self, ctx) -> dict:
        runs, fresh = ctx["runs"], ctx["fresh"]
        arms = [a for run in runs for rd in run["rounds"] for a in rd["arms"]]
        generated = sum(a.get("generated") or 0 for a in arms)
        rejected = sum(a.get("generator_rejected") or 0 for a in arms)
        errors = Counter()
        for a in arms:
            e = a.get("generation_error")
            if e:
                errors[_error_kind(e)] += 1
        models = {m["name"]: m for m in self.data.models()["model"]}
        per = defaultdict(list)
        for r in fresh:
            if r.get("model") and r["model"] != "hand" and not r["candidate_id"].startswith("seed_"):
                per[r["model"]].append(r)
        mrows = []
        for m, xs in per.items():
            s = _abs_sharpe(xs)
            mrows.append({"model": m, "alphas": len(xs), "mean_abs_sharpe": _mean(s),
                          "share_1": _share(sum(1 for v in s if v >= 1), len(s)),
                          "best": max((x["sharpe"] for x in xs if x.get("sharpe") is not None),
                                      key=abs, default=None),
                          "repair": sum(1 for x in xs if x.get("decision") == "repair"),
                          "lineage_accepts": (models.get(m) or {}).get("accepted_lineages"),
                          "submitted": (models.get(m) or {}).get("submitted")})
        mrows.sort(key=lambda x: -(x["mean_abs_sharpe"] or 0))
        s = _abs_sharpe(fresh)
        m = _mean(s)
        q = [run.get("generation_quality") for run in runs if isinstance(run.get("generation_quality"), dict)]
        qrows = [{"run": x.get("run_id"), "fresh": x.get("fresh_alphas"),
                  "mean_abs_sharpe": x.get("mean_abs_sharpe"),
                  "one_source": x.get("one_source_or_less"),
                  "two_datasets": x.get("two_or_more_datasets"),
                  "crowded": x.get("all_fields_crowded_or_heavy"),
                  "best_1": x.get("best_abs_sharpe_at_least_1")} for x in q]
        return {
            "id": "generator", "name": "Alpha Generator", "group": "make",
            "role": "Writes new Fast Expression alphas from each arm's hypotheses, the market's "
                    "catalog fields, lessons and past results; every expression passes the "
                    "validator before it can reach BRAIN.",
            "headline": [f"{len(fresh)} fresh alphas", f"mean |S| {m if m is not None else '–'}"],
            "health": _band(m, GOOD_ABS_SHARPE, WARN_ABS_SHARPE),
            "health_why": "mean |Sharpe| of fresh alphas (green >= "
                          f"{GOOD_ABS_SHARPE}, yellow >= {WARN_ABS_SHARPE})",
            "tiles": [_tile("Written (runs)", generated, f"{rejected} refused by the validator"),
                      _tile("Fresh alphas simulated", len(fresh)),
                      _tile("Mean |Sharpe|", m if m is not None else "–", tone="sharpe"),
                      _tile("|Sharpe| >= 1", _share(sum(1 for v in s if v >= 1), len(s)) or "–",
                            "share of fresh alphas", tone="pct"),
                      _tile("Generation errors", sum(errors.values()),
                            ", ".join(f"{k} {v}" for k, v in errors.most_common(2)))],
            "bars": [{"title": "Mean |Sharpe| of fresh alphas by model", "fmt": "num2",
                      "rows": [{"label": x["model"], "value": x["mean_abs_sharpe"] or 0}
                               for x in mrows]}],
            "tables": [{"title": "Generator models", "cols": [
                ("model", "Model", "mono"), ("alphas", "Fresh alphas", "int"),
                ("mean_abs_sharpe", "Mean |S|", "num2"), ("share_1", "|S| >= 1", "pct"),
                ("best", "Best", "sharpe"), ("repair", "Sent to repair", "int"),
                ("lineage_accepts", "Accepted lineages", "int"),
                ("submitted", "Submitted", "int")], "rows": mrows},
                {"title": "Fresh-alpha quality per run (cli quality)", "cols": [
                    ("run", "Run", "mono"), ("fresh", "Fresh", "int"),
                    ("mean_abs_sharpe", "Mean |S|", "num2"), ("one_source", "One source", "pct"),
                    ("two_datasets", "2+ datasets", "pct"), ("crowded", "Only crowded", "pct"),
                    ("best_1", "|S| >= 1", "int")], "rows": list(reversed(qrows))[:20]}],
        }

    def _prefilter(self, ctx) -> dict:
        arms = [(run["run_id"], a) for run in ctx["runs"] for rd in run["rounds"] for a in rd["arms"]]
        generated = sum(a.get("generated") or 0 for _, a in arms)
        drops, kinds = [], Counter()
        for rid, a in arms:
            for item in a.get("prefilter_dropped") or []:
                cid, why = (item + [""])[:2] if isinstance(item, list) else (str(item), "")
                k = ("near duplicate" if "near duplicate" in why else
                     "duplicate" if "duplicate" in why else
                     "model score" if "score" in why else "other")
                kinds[k] += 1
                drops.append({"run": rid, "candidate_id": cid, "why": why})
        rate = _share(len(drops), generated)
        return {
            "id": "prefilter", "name": "Pre-Filter", "group": "make",
            "role": "Cheap checks before anything is simulated: validator, exact duplicates and "
                    "near duplicates (term-set similarity) of memory or the batch, optional "
                    "model score. Repairs are exempt.",
            "headline": [f"{len(drops)} dropped", f"{_pct(rate)} of written"],
            "health": _band(rate, 0.25, 0.5, higher=False) if rate is not None else "none",
            "health_why": "share of written alphas dropped (green <= 25%, yellow <= 50%: a high "
                          "share means the Generator repeats itself)",
            "tiles": [_tile("Alphas written", generated), _tile("Dropped", len(drops)),
                      _tile("Drop rate", rate if rate is not None else "–", tone="pct")],
            "bars": [{"title": "Why alphas were dropped", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in kinds.most_common()]}],
            "tables": [{"title": "Latest drops", "cols": [
                ("run", "Run", "mono"), ("candidate_id", "Alpha", "mono"),
                ("why", "Why", "wrap")], "rows": list(reversed(drops))[:40]}],
        }

    def _critic(self, ctx) -> dict:
        since = ctx["since"]
        verdicts = defaultdict(Counter)
        source = Counter()
        for model, role, verdict, src, created in self._query(
                "SELECT critic_model, role, verdict, source, created_at FROM critic_reviews"):
            if since and created < since:
                continue
            if role != "primary":
                continue
            verdicts[model or "rules"][verdict] += 1
            source[src] += 1
        d = self.data
        revised = [r for r in ctx["rows"] if r.get("lever") == "critic_revision"
                   and r["status"] == "complete"]
        plain = [r for r in ctx["fresh"] if r.get("lever") != "critic_revision"]
        mr, mp = _mean(_abs_sharpe(revised)), _mean(_abs_sharpe(plain))
        dropped = [(run["run_id"], item) for run in ctx["runs"] for rd in run["rounds"]
                   for a in rd["arms"] for item in a.get("critic_dropped") or []]
        total = sum(sum(c.values()) for c in verdicts.values())
        vrows = [{"critic": m, "reviews": sum(c.values()), "simulate": c.get("simulate", 0),
                  "revise": c.get("revise", 0), "drop": c.get("drop", 0),
                  "revise_share": _share(c.get("revise", 0), sum(c.values()))}
                 for m, c in sorted(verdicts.items(), key=lambda kv: -sum(kv[1].values()))]
        lift = _r(mr - mp, 2) if mr is not None and mp is not None else None
        return {
            "id": "critic", "name": "Critic & Debate", "group": "make",
            "role": "Reviews each fresh alpha before BRAIN: rule checks plus a model from a "
                    "different maker than the generator; it lets the alpha through, revises it "
                    "(child _c1) or drops it; a judge settles contested cases.",
            "headline": [f"{total} reviews", f"{len(revised)} revisions simulated"],
            "health": _band(lift, 0.0, -0.15),
            "health_why": "mean |Sharpe| of revised alphas minus unrevised fresh alphas "
                          "(green >= 0: revisions do not make alphas worse)",
            "tiles": [_tile("Reviews (primary)", total,
                            ", ".join(f"{k} {v}" for k, v in source.items())),
                      _tile("Revisions simulated", len(revised)),
                      _tile("Mean |S| revised", mr if mr is not None else "–", tone="sharpe"),
                      _tile("Mean |S| not revised", mp if mp is not None else "–", tone="sharpe"),
                      _tile("Dropped by Critic/judge", len(dropped))],
            "bars": [{"title": "Share of reviews that revise, by critic", "fmt": "pct",
                      "rows": [{"label": x["critic"], "value": x["revise_share"] or 0}
                               for x in vrows]}],
            "tables": [{"title": "Verdicts by critic", "cols": [
                ("critic", "Critic", "mono"), ("reviews", "Reviews", "int"),
                ("simulate", "Simulate", "int"), ("revise", "Revise", "int"),
                ("drop", "Drop", "int"), ("revise_share", "Revise share", "pct")], "rows": vrows},
                {"title": "Latest drops", "cols": [("run", "Run", "mono"),
                                                   ("candidate_id", "Alpha", "mono"),
                                                   ("why", "Why", "wrap")],
                 "rows": [{"run": rid, "candidate_id": (it + [""])[0] if isinstance(it, list) else it,
                           "why": (it + ["", ""])[1] if isinstance(it, list) else ""}
                          for rid, it in reversed(dropped)][:30]},
                {"title": "Debate judge", "cols": [("note", "Note", "wrap")],
                 "rows": [{"note": "The judge's rulings are not stored yet (memory keeps the "
                                   "critic reviews and the drops above)."}]}],
        }

    def _simulator(self, ctx) -> dict:
        since = ctx["since"]
        statuses, kinds = Counter(), Counter()
        for status, payload, created in self._query(
                "SELECT status, payload_json, created_at FROM results"):
            if since and created < since:
                continue
            statuses[status] += 1
            if status != "complete":
                notes = " ".join(json.loads(payload).get("notes") or [])
                kinds[_failure_kind(status, notes)] += 1
        first_result = {}
        for cid, created in self._query(
                "SELECT candidate_id, MIN(created_at) FROM results WHERE status = 'complete' "
                "GROUP BY candidate_id"):
            first_result[cid] = created
        minutes = defaultdict(list)
        for cid, submitted in self._query(
                "SELECT candidate_id, MAX(submitted_at) FROM pending_submissions "
                "GROUP BY candidate_id"):
            done = first_result.get(cid)
            row = ctx["by_id"].get(cid)
            if not done or not row or (since and done < since):
                continue
            try:
                m = (datetime.fromisoformat(done) - datetime.fromisoformat(submitted)).total_seconds() / 60
            except ValueError:
                continue
            if 0 <= m < 24 * 60:
                minutes[row["region"] or "?"].append(m)
        total = sum(statuses.values())
        ok = _share(statuses.get("complete", 0), total)
        allm = [x for v in minutes.values() for x in v]
        recovered = sum(len(run.get("recovered_results") or []) for run in ctx["runs"])
        cancelled = sum(len(run.get("cancelled_stuck") or []) for run in ctx["runs"])
        reg = [{"region": k, "simulations": len(v), "median_min": _r(statistics.median(v), 1),
                "p90_min": _r(sorted(v)[int(0.9 * (len(v) - 1))], 1)}
               for k, v in sorted(minutes.items(), key=lambda kv: -statistics.median(kv[1]))]
        return {
            "id": "simulator", "name": "BRAIN Simulator", "group": "test",
            "role": "Submits alphas to WorldQuant BRAIN (6 at a time), polls them, fetches "
                    "results and checks, retries BRAIN's own errors, recovers late results at "
                    "the next start and cancels simulations stuck on BRAIN.",
            "headline": [f"{total} results", f"{_pct(ok)} complete"],
            "health": _band(ok, 0.92, 0.85),
            "health_why": "share of results that came back complete (green >= 92%, yellow >= 85%)",
            "tiles": [_tile("Results", total), _tile("Complete", ok if ok is not None else "–",
                                                     tone="pct"),
                      _tile("Median time on BRAIN",
                            f"{_r(statistics.median(allm), 1)} min" if allm else "–",
                            "submit to first result"),
                      _tile("Recovered late", recovered, "results found at a later start"),
                      _tile("Cancelled stuck", cancelled)],
            "bars": [{"title": "Not complete: why", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in kinds.most_common()]},
                     {"title": "Median minutes on BRAIN by region", "fmt": "num1",
                      "rows": [{"label": x["region"], "value": x["median_min"]} for x in reg]}],
            "tables": [{"title": "Time on BRAIN by region", "cols": [
                ("region", "Region", ""), ("simulations", "Simulations", "int"),
                ("median_min", "Median min", "num1"), ("p90_min", "90th pct min", "num1")],
                "rows": reg}],
        }

    def _evaluator(self, ctx) -> dict:
        rows = ctx["rows"]
        dec = Counter(r.get("decision") or "none" for r in rows)
        cls = Counter(r["failure_class"] for r in rows
                      if r.get("decision") in ("repair", "reject") and r.get("failure_class"))
        checks = Counter(c["name"] for r in rows for c in r.get("failed_checks") or [])
        pending = Counter(c for r in rows if r.get("decision") == "pending"
                          for c in r.get("pending_checks") or [])
        n = len(rows)
        near = _share(dec.get("accept", 0) + dec.get("repair", 0), n)
        return {
            "id": "evaluator", "name": "Evaluator", "group": "test",
            "role": "Decides each result from BRAIN's own checks: accept, repair (a near miss a "
                    "playbook lever can address), reject or pending (a BRAIN check not finished, "
                    "or a submission-only check failed).",
            "headline": [f"{dec.get('accept', 0)} accept · {dec.get('repair', 0)} repair",
                         f"{dec.get('reject', 0)} reject · {dec.get('pending', 0)} pending"],
            "health": _band(near, 0.25, 0.12),
            "health_why": "share of simulated alphas that are accepted or worth a repair "
                          "(green >= 25%, yellow >= 12%)",
            "tiles": [_tile("Decided", n), _tile("Accept", dec.get("accept", 0), tone="good"),
                      _tile("Repair", dec.get("repair", 0), tone="warn"),
                      _tile("Reject", dec.get("reject", 0), tone="bad"),
                      _tile("Pending", dec.get("pending", 0), "waiting on BRAIN checks")],
            "bars": [{"title": "Failure class (repair and reject)", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in cls.most_common()]},
                     {"title": "Most failed BRAIN checks", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in checks.most_common(14)]}],
            "tables": [{"title": "Pending: BRAIN checks not finished", "cols": [
                ("check", "Check", "mono"), ("alphas", "Alphas", "int")],
                "rows": [{"check": k, "alphas": v} for k, v in pending.most_common()]}],
        }

    def _auditor(self, ctx) -> dict:
        since = ctx["since"]
        defl = []
        recorded = Counter()
        for payload, created in self._query(
                "SELECT payload_json, created_at FROM decisions"):
            if since and created < since:
                continue
            p = json.loads(payload)
            for g in p.get("gate_results") or []:
                if g.get("name") == "deflated_sharpe" and g.get("value") is not None:
                    defl.append({"candidate_id": p.get("candidate_id"), "value": _r(g["value"], 3),
                                 "passed": g.get("passed"), "note": g.get("note")})
                elif g.get("name") in ("pool_correlation", "marginal_pool_sharpe_gain") \
                        and g.get("passed") is False:
                    recorded[g["name"]] += 1
        flags = [(run["run_id"], f) for run in ctx["runs"] for f in run.get("overfitting_flags") or []]
        blend = [(run["run_id"], f) for run in ctx["runs"] for f in run.get("blend_flags") or []]
        low = sum(1 for x in defl if x["passed"] is False)
        share = _share(low, len(defl))
        return {
            "id": "auditor", "name": "Overfitting & Risk", "group": "test",
            "role": "At accept time: deflated Sharpe over the trials on the same dataset, pool "
                    "correlation and diversity, blend stability. Under brain_checks_only these "
                    "raise flags and never change a decision.",
            "headline": [f"{len(defl)} audited accepts", f"{len(flags) + len(blend)} flags"],
            "health": _band(share, 0.0001, 0.25, higher=False) if defl else "none",
            "health_why": "share of audited accepts whose deflated Sharpe fell below its floor "
                          "(green: none, yellow <= 25%)",
            "tiles": [_tile("Accepts audited", len(defl)),
                      _tile("Deflated Sharpe below floor", low),
                      _tile("Median deflated Sharpe", _median([x["value"] for x in defl]) or "–"),
                      _tile("Overfitting flags", len(flags)), _tile("Blend stability flags", len(blend))],
            "bars": [{"title": "Pool checks that failed (recorded only)", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in recorded.items()]}],
            "tables": [{"title": "Deflated Sharpe of accepts", "cols": [
                ("candidate_id", "Alpha", "alpha"), ("value", "Deflated", "num2"),
                ("passed", "Above floor", ""), ("note", "How", "wrap")],
                "rows": list(reversed(defl))[:30]},
                {"title": "Flags", "cols": [("run", "Run", "mono"), ("flag", "Flag", "wrap")],
                 "rows": [{"run": rid, "flag": f.get("flag") if isinstance(f, dict) else str(f)}
                          for rid, f in reversed(flags + blend)][:30]}],
        }

    def _children(self, ctx, levers=None) -> list[dict]:
        out = []
        for r in ctx["rows"]:
            lev = r.get("lever")
            if not lev or lev == "critic_revision" or (levers and lev not in levers):
                continue
            p = ctx["by_id"].get(r.get("parent_id"))
            ds = (r["sharpe"] - p["sharpe"]) if (p and r.get("sharpe") is not None
                                                 and p.get("sharpe") is not None
                                                 and r["status"] == "complete"
                                                 and p["status"] == "complete") else None
            out.append({**r, "d_sharpe": ds, "parent_class": (p or {}).get("failure_class")})
        return out

    def _repair(self, ctx) -> dict:
        kids = self._children(ctx)
        model = [k for k in kids if k["lever"] in MODEL_LEVERS]
        rules = [k for k in kids if k["lever"] not in MODEL_LEVERS]
        acc = [k for k in kids if k.get("decision") == "accept"]
        pipe_acc = [k for k in acc if not k["candidate_id"].startswith("hand_")]
        waves = [w for run in ctx["runs"] for w in run.get("repair_waves") or []]
        sizes = Counter(len(w.get("fixes") or {}) for w in waves)
        blocked = Counter()
        for run in ctx["runs"]:
            for x in (run.get("resumed_repairs") or []) + []:
                for n in x.get("notes") or []:
                    if n.startswith("no repair"):
                        blocked[_block_kind(n)] += 1
        ds = [k["d_sharpe"] for k in kids if k["d_sharpe"] is not None]
        up = _share(sum(1 for v in ds if v > 0), len(ds))

        def grp(xs):
            v = [x["d_sharpe"] for x in xs if x["d_sharpe"] is not None]
            return {"children": len(xs), "accept": sum(1 for x in xs if x.get("decision") == "accept"),
                    "median_d": _median(v), "up": _share(sum(1 for a in v if a > 0), len(v))}

        lev_rows = []
        by = defaultdict(list)
        for k in kids:
            by[k["lever"]].append(k)
        for lev, xs in by.items():
            g = grp(xs)
            lev_rows.append({"lever": lev, "who": "model" if lev in MODEL_LEVERS else "rules", **g})
        lev_rows.sort(key=lambda x: -x["children"])
        cls_rows = []
        byc = defaultdict(list)
        for k in kids:
            byc[k["parent_class"] or "?"].append(k)
        for c, xs in byc.items():
            cls_rows.append({"class": c, **grp(xs)})
        cls_rows.sort(key=lambda x: -x["children"])
        gm, gr = grp(model), grp(rules)
        return {
            "id": "repair", "name": "Repair Agent", "group": "fix",
            "role": "Turns near misses into waves of up to 4 fixes (rule rewrites first, at most "
                    "one model lever), learns which fix works for which failure, and keeps a "
                    "repair budget per lineage.",
            "headline": [f"{len(kids)} repair children", f"{_pct(up)} raised Sharpe"],
            "health": _band(up, 0.5, 0.35),
            "health_why": "share of repair children whose Sharpe beat their parent's "
                          "(green >= 50%, yellow >= 35%)",
            "tiles": [_tile("Repair children", len(kids), f"{len(waves)} waves in runs"),
                      _tile("Accepted", len(acc), f"{len(pipe_acc)} by the pipeline, "
                                                  f"{len(acc) - len(pipe_acc)} by hand", tone="good"),
                      _tile("Raised Sharpe", up if up is not None else "–", tone="pct"),
                      _tile("Rule fixes", gr["children"],
                            f"median ΔS {gr['median_d'] if gr['median_d'] is not None else '–'}"),
                      _tile("Model fixes", gm["children"],
                            f"median ΔS {gm['median_d'] if gm['median_d'] is not None else '–'}")],
            "bars": [{"title": "Share that raised Sharpe, by fix (tried 3+ times)", "fmt": "pct",
                      "rows": [{"label": x["lever"], "value": x["up"] or 0}
                               for x in lev_rows if x["children"] >= 3][:18]},
                     {"title": "Why open repairs got no new wave", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in blocked.most_common()]},
                     {"title": "Repair wave size", "fmt": "int",
                      "rows": [{"label": f"{k} fixes", "value": v} for k, v in sorted(sizes.items())]}],
            "tables": [{"title": "Fixes", "cols": [
                ("lever", "Fix", "mono"), ("who", "Written by", ""), ("children", "Tried", "int"),
                ("accept", "Accepted", "int"), ("median_d", "Median ΔSharpe", "delta"),
                ("up", "Raised Sharpe", "pct")], "rows": lev_rows},
                {"title": "By the parent's failure class", "cols": [
                    ("class", "Parent class", ""), ("children", "Children", "int"),
                    ("accept", "Accepted", "int"), ("median_d", "Median ΔSharpe", "delta"),
                    ("up", "Raised Sharpe", "pct")], "rows": cls_rows}],
        }

    def _blend(self, ctx) -> dict:
        kids = self._children(ctx, set(BLEND_LEVERS))
        rows = []
        for lev in BLEND_LEVERS:
            xs = [k for k in kids if k["lever"] == lev]
            if not xs:
                continue
            v = [x["d_sharpe"] for x in xs if x["d_sharpe"] is not None]
            prod = [x["prod_corr"] for x in xs if x.get("prod_corr") is not None]
            rows.append({"lever": lev, "children": len(xs),
                         "accept": sum(1 for x in xs if x.get("decision") == "accept"),
                         "median_d": _median(v), "up": _share(sum(1 for a in v if a > 0), len(v)),
                         "median_prod": _median(prod),
                         "best": max((x["sharpe"] for x in xs if x.get("sharpe") is not None),
                                     default=None)})
        acc = sum(x["accept"] for x in rows)
        all_acc = [r for r in ctx["rows"] if r.get("decision") == "accept"]
        blended = sum(1 for r in all_acc if r.get("lever") in BLEND_LEVERS
                      or "blend" in ((self.data.cands.get(r["candidate_id"]) or {})
                                     .get("hypothesis") or "").lower())
        return {
            "id": "blend", "name": "Blend Planner", "group": "fix",
            "role": "Blends a close near miss with a partner signal from another dataset (planned "
                    "by a model and reviewed by another maker, analyst revision breadth by rule, "
                    "or a partner that already made an accepted blend), and tests parts alone.",
            "headline": [f"{len(kids)} blend children", f"{acc} accepted"],
            "health": "good" if acc else ("warn" if kids else "none"),
            "health_why": "green when a pipeline blend reached accept in the range",
            "tiles": [_tile("Blend children", len(kids)), _tile("Accepted", acc, tone="good"),
                      _tile("Accepts that are blends", f"{blended} of {len(all_acc)}",
                            "pipeline and hand, any lever"),
                      _tile("Median PROD corr.", _median([x["prod_corr"] for x in kids
                                                          if x.get("prod_corr") is not None]) or "–",
                            "of blend children with a value")],
            "bars": [{"title": "Median ΔSharpe by blend lever", "fmt": "delta",
                      "rows": [{"label": x["lever"], "value": x["median_d"] or 0} for x in rows]}],
            "tables": [{"title": "Blend levers", "cols": [
                ("lever", "Lever", "mono"), ("children", "Tried", "int"),
                ("accept", "Accepted", "int"), ("median_d", "Median ΔSharpe", "delta"),
                ("up", "Raised Sharpe", "pct"), ("median_prod", "Median PROD", "num3"),
                ("best", "Best Sharpe", "sharpe")], "rows": rows}],
        }

    def _pool(self, ctx) -> dict:
        p = self.data.pool()
        pool = p["pool"]
        acc = [r for r in ctx["rows"] if r.get("decision") == "accept"]
        prods = [r["prod_corr"] for r in acc if r.get("prod_corr") is not None]
        pp = sum(len(run.get("power_pool_candidates") or []) for run in ctx["runs"])
        fresh_lin = [a for a in p["accepted_not_in_pool"] if not a.get("sibling_in_pool")]
        return {
            "id": "pool", "name": "Pool & Submissions", "group": "out",
            "role": "Alphas the owner submitted on BRAIN (added by hand with cli pool "
                    "--submitted); accepted alphas wait here for that choice.",
            "headline": [f"{len(pool)} submitted", f"{len(acc)} accepted in range"],
            "health": "good" if pool else "none",
            "health_why": "green once anything is submitted",
            "tiles": [_tile("Submitted", len(pool), " · ".join(sorted({a['region'] or '?' for a in pool}))),
                      _tile("Accepted in range", len(acc), tone="good"),
                      _tile("New lineages not submitted", len(fresh_lin)),
                      _tile("Waiting on BRAIN checks", len(p["awaiting_checks"])),
                      _tile("Median PROD of accepts", _median(prods) or "–"),
                      _tile("Power Pool candidates", pp)],
            "bars": [{"title": "Submitted alphas by region", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in
                               Counter(a["region"] or "?" for a in pool).most_common()]}],
            "tables": [{"title": "Submitted", "cols": [
                ("candidate_id", "Alpha", "alpha"), ("region", "Region", ""),
                ("dataset", "Dataset", "mono"), ("sharpe", "Sharpe", "sharpe"),
                ("fitness", "Fitness", "num2"), ("prod_corr", "PROD", "num3")], "rows": pool}],
        }

    def _lessons(self, ctx) -> dict:
        since = ctx["since"]
        writes = defaultdict(lambda: {"source": set(), "n": 0, "created": ""})
        latest_rows = []
        for batch, audience, scope, text, src, created in self._query(
                "SELECT batch_id, audience, scope, text, source, created_at FROM lessons ORDER BY id"):
            if since and created < since:
                continue
            w = writes[batch]
            w["source"].add(src)
            w["n"] += 1
            w["created"] = created
            latest_rows.append({"batch": batch, "audience": audience, "scope": scope,
                                "text": text, "source": src, "created": created})
        order = sorted(writes, key=lambda b: writes[b]["created"])
        last = order[-1] if order else None
        model_writes = sum(1 for b in order if "model" in writes[b]["source"])
        notes = Counter()
        for run in ctx["runs"]:
            for n in ((run.get("lessons") or {}).get("notes") or []):
                notes[_lesson_note(n)] += 1
        share = _share(model_writes, len(order))
        return {
            "id": "lessons", "name": "Lesson Writer", "group": "learn",
            "role": "After every batch, measures what each change did across memory and writes "
                    "short lessons (rules, or a model that must cite the numbers) that the next "
                    "Generator and Repair Agent read.",
            "headline": [f"{len(order)} writes", f"{_pct(share)} by a model"],
            "health": "good" if order else "none",
            "health_why": "green when lessons were written in the range",
            "tiles": [_tile("Writes", len(order)),
                      _tile("Written by a model", model_writes, "the rest by rules"),
                      _tile("Lessons in the latest write", writes[last]["n"] if last else 0),
                      _tile("Latest write", (writes[last]["created"] or "")[:16].replace("T", " ") if last else "–")],
            "bars": [{"title": "Why a model write fell back to rules", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in notes.most_common()]}],
            "tables": [{"title": "Latest lessons", "cols": [
                ("audience", "For", ""), ("scope", "Scope", "mono"), ("source", "By", ""),
                ("text", "Lesson", "wrap")],
                "rows": [x for x in latest_rows if x["batch"] == last]}],
        }

    def _models(self, ctx) -> dict:
        calls, down, reasons = Counter(), Counter(), Counter()
        too, empty, pauses = Counter(), Counter(), Counter()
        for run in ctx["runs"]:
            calls.update(run.get("model_calls_by_model") or {})
            for m, why in (run.get("models_down") or {}).items():
                down[m] += 1
                reasons[_error_kind(str(why))] += 1
            too.update(run.get("too_large_calls") or {})
            empty.update(run.get("empty_replies") or {})
            pauses.update(run.get("rate_limit_pauses") or {})
        names = sorted(set(calls) | set(down), key=lambda m: -calls.get(m, 0))
        rows = [{"model": m, "calls": calls.get(m, 0), "down_in_runs": down.get(m, 0),
                 "too_large": too.get(m, 0), "empty": empty.get(m, 0),
                 "paused": pauses.get(m, 0)} for m in names]
        nruns = len(ctx["runs"])
        lost = _r(sum(down.values()) / nruns, 2) if nruns else None
        return {
            "id": "models", "name": "Models (LLM layer)", "group": "infra",
            "role": "Free hosted models behind every model-using agent: paced to each host's "
                    "per-minute limits, retried on busy servers, sized to fit, failed over "
                    "when a model goes down.",
            "headline": [f"{sum(calls.values())} calls", f"{lost if lost is not None else '–'} lost per run"],
            "health": _band(lost, 1.0, 2.0, higher=False) if lost is not None else "none",
            "health_why": "models down per run on average (green <= 1, yellow <= 2)",
            "tiles": [_tile("Model calls", sum(calls.values()), f"{nruns} runs"),
                      _tile("Models down (run-model pairs)", sum(down.values())),
                      _tile("Too-large requests", sum(too.values())),
                      _tile("Empty replies", sum(empty.values())),
                      _tile("Rate-limit pauses", sum(pauses.values()))],
            "bars": [{"title": "Calls by model", "fmt": "int",
                      "rows": [{"label": x["model"], "value": x["calls"]} for x in rows]},
                     {"title": "Why models went down", "fmt": "int",
                      "rows": [{"label": k, "value": v} for k, v in reasons.most_common()]}],
            "tables": [{"title": "Models", "cols": [
                ("model", "Model", "mono"), ("calls", "Calls", "int"),
                ("down_in_runs", "Down in runs", "int"), ("too_large", "Too large", "int"),
                ("empty", "Empty replies", "int"), ("paused", "Paused", "int")], "rows": rows}],
        }

    def _memory(self, ctx) -> dict:
        counts = {}
        for t in ("candidates", "results", "decisions", "critic_reviews", "lessons",
                  "arm_designs", "pool_events"):
            got = self._query(f"SELECT COUNT(*) FROM {t}")
            counts[t] = got[0][0] if got else 0
        size = self.data.db.stat().st_size if self.data.db.exists() else 0
        return {
            "id": "memory", "name": "Memory", "group": "infra",
            "role": "Append-only SQLite store of every candidate, result, decision, review, "
                    "lesson and arm design: the warm start for the Director, the evidence for "
                    "the Repair Agent and Lesson Writer, and this dashboard's source.",
            "headline": [f"{counts['candidates']} candidates", f"{_r(size / 1e6, 1)} MB"],
            "health": "none", "health_why": "",
            "tiles": [_tile(k.replace("_", " ").capitalize(), v) for k, v in counts.items()]
                     + [_tile("Size", f"{_r(size / 1e6, 1)} MB")],
            "bars": [], "tables": [],
        }


# ------------------------------------------------------------------ text buckets

def _pct(x):
    return f"{round(x * 100)}%" if x is not None else "–"


def _error_kind(text: str) -> str:
    t = text.lower()
    for key, label in (("429", "rate limit / quota"), ("quota", "rate limit / quota"),
                       ("empty", "empty reply"), ("413", "request too large"),
                       ("too large", "request too large"), ("503", "server busy"),
                       ("500", "server error"), ("502", "server error"),
                       ("timed out", "timeout"), ("timeout", "timeout"),
                       ("budget", "call budget"), ("not set", "no key")):
        if key in t:
            return label
    return "other"


def _failure_kind(status: str, notes: str) -> str:
    if status == "timeout":
        return "timeout (our wait)"
    n = notes.lower()
    if "cancelled" in n:
        return "cancelled (stuck on BRAIN)"
    if "submit_rejected" in n or "rejected the simulation" in n:
        return "refused by BRAIN at submit"
    if "empty alpha" in n:
        return "empty alpha"
    if "poll_error" in n:
        return "poll error"
    if "error while running" in n or "no message" in n or "not retrieved" in n:
        return "BRAIN internal error"
    if "brain_simulation_failed" in n:
        # BRAIN refused the expression itself (operator limit, reserved or unused
        # variable, unknown argument, units); the validator now catches these
        return "expression refused by BRAIN"
    return "other"


def _block_kind(note: str) -> str:
    n = note.lower()
    for key, label in (("wave size 0", "too far from accept"), ("depth", "depth limit"),
                       ("stopped improving", "patience"),
                       ("trials", "trials per lineage"), ("already has an accepted", "lineage accepted"),
                       ("budget", "lineage budget"), ("no applicable", "no fix applies"),
                       ("far", "too far from accept")):
        if key in n:
            return label
    return "other"


def _lesson_note(note: str) -> str:
    n = note.lower()
    if "too large" in n:
        return "request too large"
    if "passed the checks" in n:
        return "no model lesson passed the checks"
    if "unavailable" in n:
        return "model unavailable"
    if "unusable" in n:
        return "reply unusable"
    return re.sub(r"\d+", "N", note)[:50]

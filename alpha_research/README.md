# alpha_research: deterministic core (Phases 1 and 2) and the LLM agents (Phase 3)

This is the multi-agent alpha research system: the rule-based backbone, the LLM agents
(Generator, Pre-Filter, Critic, Debate judge, Repair, Strategy Evolution), the research
loop that connects them, and a real BRAIN API client. Only two modules reach the
network: `llm.py` (the model) and `brain_api.py` (BRAIN). Tests and fixture runs use a
fixture-backed BRAIN client and never touch the network. The real client follows the API
as BRAIN's own web app uses it, and was confirmed against a live capture from our account
on 2026-11-03 (OQ-2, see "Real BRAIN client" below).

| Module | Role in the architecture |
|---|---|
| `schemas.py` | CandidateRecord / ResultRecord / DecisionRecord contracts |
| `config.py` | loads and validates `config/thresholds.yaml` |
| `brain_client.py`, `simulator.py` | Backtester: validate, submit/resume, poll, retry, normalize, persist |
| `brain_api.py` | the only module that talks to BRAIN: login, `RealBrainClient`, response translation, operator and datafield catalogs |
| `metric_validator.py` | fitness / yearly / margin tripwires on every result |
| `data_scientist.py` | Datafield Analysis Agent (coverage, update gaps, tails, NaN pattern, redundancy) |
| `evaluator.py` | Quantitative Evaluation: hard gates, failure class, decision |
| `risk.py` | Risk Assessment Agent: drawdown, leg balance, top-PnL removal, concentration, weak year |
| `diversity.py`, `pool.py` | Diversity Agent and the Alpha Pool |
| `auditor.py` | Overfitting Auditor: variant counts, deflated Sharpe, OS/IS tracking |
| `memory.py` | Memory Agent: append-only SQLite store |
| `repair.py` | Repair Agent playbook (lever lookup only; `repair_agent.py` applies them) |
| `lever_stats.py` | lever learning: what each repair lever fixed so far (from memory) ranks the levers |
| `orchestrator.py` | Research Director: Thompson sampling with floor quotas |
| `research_loop.py` | Research Loop Agent: experiment ids, duplicates, lineage, queue, routing |
| `pipeline.py`, `cli.py` | deterministic end-to-end wiring |
| `generator.py` | Alpha Generator Agent: hypothesis or paper to validated candidates (Phase 3a) |
| `fastexpr.py` | Fast Expression parser and validator that gates everything the generator writes |
| `llm.py` | the only module that talks to a model: `LLMClient` protocol, scripted client, real client |
| `prefilter.py` | Cheap Pre-Filter: drops invalid, already-simulated and near-duplicate candidates before BRAIN |
| `critic.py` | Critic (rule checks plus model review) and Debate judge |
| `repair_agent.py` | Repair Agent: applies playbook levers (mechanical rewrites, or the model) |
| `strategy.py` | Strategy Evolution: learns from memory, writes guidance and new hypotheses as a new prompt version |
| `research.py` | the research loop that connects every agent (`cli research`) |
| `prompts.py` | every prompt for the Pre-Filter, Critic, Debate judge, Repair and Strategy agents |

## Setup

Setting this up on a new laptop? Follow `../SETUP.md` (step by step, free keys only).

Python 3.11 or newer. Dependencies: pandas, numpy, scipy, pyyaml, pytest.

```bash
cd alpha_research
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

Without installing, prefix commands with `PYTHONPATH=src`.

The real models need keys in the environment, and Claude also needs the optional extra.
Tests and `--llm scripted` need neither. Set only the keys for the providers your
`config/agents.yaml` uses:

```bash
# Each key is read by llm.py only and never written anywhere. `read -s` keeps it off the
# screen and out of shell history: run it, paste the key, press Enter.
read -s GEMINI_API_KEY && export GEMINI_API_KEY          # gemini-* ids (free tier: Flash models)
read -s GROQ_API_KEY && export GROQ_API_KEY              # groq:... ids (free plan: Qwen, gpt-oss)
read -s NVIDIA_API_KEY && export NVIDIA_API_KEY          # nvidia:... ids (build.nvidia.com: Llama, DeepSeek)
read -s CEREBRAS_API_KEY && export CEREBRAS_API_KEY      # cerebras:<name> ids (optional; trial credit, no permanent free tier)
read -s OPENROUTER_API_KEY && export OPENROUTER_API_KEY  # plain <maker>/<model> ids (free ones end in :free)
pip install -e ".[llm]"                                  # only for Claude (claude-* ids, paid)
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
```

`config/agents.yaml` uses free models only (no Mistral, owner 2026-11-04): generators
`gemini-3.6-flash`, `groq:qwen/qwen3.8-27b`, `groq:gpt-oss-120b` (the open-weight GPT
model; ChatGPT's own API has no free tier), `nvidia:deepseek-ai/deepseek-v4.1-flash` and
`nvidia:meta/llama-3.2-90b-vision-instruct`. Each arm's critic is the first listed model from
another maker; Llama on NVIDIA is the default for the agents that run every round, so
Gemini's 20 calls a day go to its own arm. Keys come from aistudio.google.com (Gemini),
console.groq.com (Groq), build.nvidia.com (NVIDIA), cloud.cerebras.ai (Cerebras) and
openrouter.ai (OpenRouter). GitHub Models was retired on 2026-07-30; `github:` ids now fail
with that reason.

Model ids change. Before a run:

```bash
PYTHONPATH=src python3 -m alpha_research.cli models --host nvidia --filter deepseek   # what a host serves
PYTHONPATH=src python3 -m alpha_research.cli models --check   # one tiny call to every configured model
```

A hosted id is `<host>:<maker>/<model>`, or `<host>:<model>` when the name says the maker
(`groq:gpt-oss-120b`, `groq:llama-3.3-70b-versatile`; `llm.BARE_MODEL_MAKERS`). A model
that fails during a run is dropped for the rest of it, so a wrong id costs one call.

## Run the tests

```bash
pytest -q
```

## Run the pipeline on the hand-written candidates

`config/thresholds.yaml` sets the holdout to 2024-01-01..2026-11-03, the time after
BRAIN's default in-sample period on our account (OQ-9). A config whose holdout is null makes
the simulator refuse to run (exit code 2), as the spec requires. The demo below uses the
test config, which sets placeholder holdout dates and two placeholder risk limits so the
concentration and drawdown fixtures can fail:

```bash
python -m alpha_research.cli run \
    --candidates tests/fixtures/candidates/hand_written.json \
    --config tests/fixtures/thresholds_test.yaml
```

Options: `--data-dir` (default `$ALPHA_RESEARCH_DATA` or `./data`), `--client fixture|real`
(see "Real BRAIN client"), `--brain-config`, `--capture-dir`, `--fixtures-dir`, `--playbook`.
Exit codes: 0 ok, 2 config error, 3 schema error, 4 no fixture for a candidate, 5 model error,
6 `generate` produced nothing, 7 BRAIN login or API error. Each candidate prints one line:
`candidate_id | decision | failure_class | sharpe | fitness | turnover`.

Fixture runs use a virtual clock, so timeouts resolve instantly. Running the command again
on the same data dir skips everything as duplicates; delete `data/` to start over (it is
git-ignored).

## Phase 2 driver: bandit allocation rounds

```bash
python -m alpha_research.cli bandit --candidates tests/fixtures/candidates/hand_written.json
```

Arms are `(dataset, region, prompt_version)` built from the hand-written candidates.
`prompt_version` is the placeholder `pv0`. Each round allocates `--budget` slots (default
50), feeds each arm's fixture outcomes (accept = pass) and prints the slot counts. It exits
non-zero if the floor quota fails in any round.

## Alpha Generator: make alphas from a hypothesis or a paper

```bash
python -m alpha_research.cli generate \
    --hypothesis "Stocks whose analysts keep raising EPS estimates keep outperforming." \
    --settings config/generation_settings.example.yaml \
    --datafields my_datafields.json --n 10 --out generated/batch1.json
```

Input is one of `--hypothesis TEXT`, `--hypothesis-file F`, or `--paper F` (text or
markdown; convert PDFs first, e.g. `pdftotext paper.pdf paper.txt`). Simulation settings come
from `--settings` and/or flags (`--region --universe --delay --decay --neutralization
--truncation --start-date --end-date --dataset`); flags win. There are deliberately no
built-in defaults for them. The example settings file matches the hand-written fixtures,
so replace it with your account's values.

What it does:

1. For a paper, one model call extracts up to `max_hypotheses_per_paper` testable hypotheses.
2. For each hypothesis, one model call writes alphas in **Fast Expression**. The prompt lists
   the allowed operators, groups and the datafields most relevant to the hypothesis.
3. Every expression is parsed and checked (`fastexpr.py`): known operators with the right
   argument counts, valid syntax, and known datafields when a catalog is given. With BRAIN's
   field facts (a JSON catalog) a fresh alpha must also combine two sources of information
   (`generator.structure`, gen-v14): distinct signal fields beyond the base fields, price/volume
   counting as one, at least one neither crowded nor heavily used (>= `crowding.heavy_alphas`
   500 BRAIN alphas). Failures go back to the model once with the exact errors. What still
   fails is reported, never emitted.
4. Survivors are written as `CandidateRecord`s with `prompt_version` and `model` filled in.
   `batch1.json` loads straight into `cli run`. `batch1.report.json` holds the rationale for
   each alpha, warnings (for example unverified datafields), rejects with their errors,
   duplicates, and the number of model calls.

Datafield catalog (`--datafields`): a JSON list of ids (or of objects with an `id`), or a text
file with one id per line. Without it, unknown field names pass with a warning because they
cannot be checked, and the model may invent fields. Supply one for real use.

Offline: `--llm scripted --llm-script replies.json` replays a JSON list of reply strings, which
is how the tests and demos run without a key.

Limits: the generator stops at candidates. Fixture runs have no result for them, so
`cli run` on generated candidates exits 4 with an explanation; simulate them with
`--client real`. Python alphas are not generated: the pipeline submits Fast Expressions.

## Real BRAIN client

`brain_api.py` talks to `api.worldquantbrain.com` with the standard library only. Log in
details come from the environment and are never stored, logged or captured:

```bash
export BRAIN_EMAIL=you@example.com
export BRAIN_PASSWORD=...
python -m alpha_research.cli brain auth                      # check the login
python -m alpha_research.cli brain options                   # allowed regions, universes, neutralizations...
python -m alpha_research.cli brain capture --candidates generated/batch1.json --limit 1
python -m alpha_research.cli brain operators                 # diff against config/fastexpr.yaml (OQ-10)
python -m alpha_research.cli brain datafields --region USA --universe TOP3000 --delay 1 \
    --out captures/datafields_usa.json                       # then: generate --datafields ...
python -m alpha_research.cli brain datasets --region USA --universe TOP3000 --delay 1 \
    --out captures/datasets_usa.json                         # datasets with field counts
python scripts/brain_discovery.py --max-datasets 20         # every region/delay, one login (see below)
python -m alpha_research.cli run --client real --candidates generated/batch1.json \
    --config <config with a holdout set>
```

**Where the API shape comes from.** BRAIN's API docs are behind a login, so the client
was built by reading the public JavaScript of platform.worldquantbrain.com: its endpoint
paths, its `Accept: application/json;version=2.0` header, how it polls simulations, and the
sample responses its editor walkthrough ships with. Those samples are kept in
`tests/fixtures/brain_api_samples/` and the tests translate them. A live capture from our
account (2026-11-03) matched the mapping; it is kept, redacted, in
`tests/fixtures/brain_api_capture/` and a test translates it. If BRAIN's format changes, run
`brain capture` again and compare `captures/<sim id>/` with `translated.json`.
`captures/` is git-ignored.

How it works: `submit` posts the candidate's settings and expression to `/simulations` and
keeps the simulation id from the `Location` header. `poll` reports `running` while BRAIN
sends `Retry-After` or a `progress` value, treats `ERROR`, `FAIL`, `TIMEOUT` and
`detail`/`details` bodies as failures (as the web app does), then fetches the alpha's IS
stats, yearly stats, daily PnL and self-correlation. A missing piece becomes `None` with a note, never zero. A 401 triggers
one fresh login, a 429 waits (up to `rate_limit_max_wait_seconds`), and 5xx or network
errors are retried by the simulator. A submission BRAIN rejects (400) becomes a `failed`
result. When BRAIN asks for biometric verification (our consultant account does on every
new login), the CLI prints the link and waits for Enter in a terminal; without a terminal
the login fails with an error that says so.

Saved session: after a login the session cookie is saved to `session_file`
(`config/brain.yaml`, default `~/.config/qip/brain_session.txt`; refused inside the repo;
created 0600, cookie only) and the next commands reuse it, so BRAIN asks to verify again
only once it ends the session (a 401 then logs in again and saves the new one). With a
saved session `BRAIN_EMAIL` / `BRAIN_PASSWORD` are needed only for a new login.
`cli brain auth` forces a fresh login and saves it; `cli brain logout` deletes the file;
`session_file: null` turns saving off.

Mapping (matches BRAIN's samples): `is.sharpe/fitness/turnover/returns/drawdown` as
fractions, `is.margin` times 10,000 into bps, sub-universe Sharpe and cutoff from the
`LOW_SUB_UNIVERSE_SHARPE` check's value and limit, weight concentration from the
`CONCENTRATED_WEIGHT` check's value (unit still unclear), self-correlation from
`correlations/self` `max` (or the `SELF_CORRELATION` check), daily PnL from the `daily-pnl`
recordset, or else by differencing the cumulative `pnl` recordset. Yearly rows are kept
only for stage `IS`. Checks that are neither PASS nor FAIL are left out. Long and short
PnL and the drawdown date are not in BRAIN's response and stay `None`. The test-period
stats (`alpha.test`) are recorded in the notes, not gated.

BRAIN does not take start and end dates; it simulates its own period (2014-01-01 to
2023-12-31 on our consultant account; 2019-01-01 to 2023-12-31 at user level). The result notes record it as `brain_period: start..end`, and
the simulator marks a result `invalid` if that period overlaps the holdout, so a change in
BRAIN's default period cannot leak the holdout (OQ-12). BRAIN's `testPeriod` setting is
not used. Fixed settings sent with every simulation (instrument type,
pasteurization, unit and NaN handling, language) live in `config/brain.yaml`.
Up to `simulator.max_concurrent` (8) simulations run on BRAIN at once (OQ-3). With
`brain.yaml` `parallel_fetch` (on) each alpha is polled on its own thread and a finished
alpha's results, recordsets, self-correlation and checks are fetched at the same time, so
one slow fetch no longer holds the other alphas back (2026-12-01).
`cli research` needs `--max-simulations`; `--max-llm-calls` is optional (2026-11-25): without
it the run ends when every generator model has hit its own (free-tier) limit, at the
simulation budget, after `--rounds`, or after `director.stop_after_idle_rounds` rounds that
sent nothing to BRAIN. Each arm given slots gets at least `director.min_batch` (3), so one
Generator call writes several alphas. On macOS, `cli research` and `cli run --client real` keep the
computer awake until they end (`caffeinate -ims -w <pid>`; closing the lid still sleeps a
laptop); `--no-caffeinate` turns that off. Alphas are never submitted for competition.
BRAIN's daily simulation limit comes from the `X-Ratelimit-*` headers of each submit: a
research run stops before a round once at most `brain.yaml` `quota_reserve` (50) are left,
and at once on a 429 with none left; the report's `brain_quota` shows what remained. A login
lasts at most 4 h, so `cli research` logs in again at its start when less than
`relogin_within_seconds` (3 h) is left (the biometric check is asked then, not mid-run).

## Research loop: all agents connected

```bash
# BRAIN_EMAIL, BRAIN_PASSWORD and the model keys set as above
python -m alpha_research.cli research --plan config/research_plan.example.yaml \
    --config <thresholds with a holdout> --max-simulations 20 --max-llm-calls 60 \
    --per-round 5 --rounds 4 --datafields captures/datafields_usa.json
```

Each round:

1. **Research Director** splits `--per-round` simulation slots across the arms
   (dataset × region × prompt version × generator model) by Thompson sampling, with a
   floor for every arm.
   It starts from the outcomes already in memory, so a second run continues the first.
2. **Repair waves first**: a near miss gets up to `repair.fixes_per_wave` (4) different fixes
   (sized by `repair.wave_tiers` on its distance to accept: 4 at <= 0.15, 2 at <= 0.4, 2
   mechanical at <= 0.6, none beyond; none with little real edge or a failing check no lever
   fixes; a lead, best Sharpe >= `repair.lead_sharpe_share` 0.63 x BRAIN's bar, gets at least
   `lead_fixes` 2 mechanical fixes however far)
   (one per kind of change first, at most `model_levers_per_wave` 1 model-written) that are
   simulated together. When all are in, the next wave starts from the child closest to
   accept if it got closer than the parent (levers that helped its siblings first), else
   from the same parent with its next levers; the Director is credited once per wave.
   Queued waves are taken whole, up to `repair.waves_per_round` (2) and
   `repair.max_share_per_round` (1.0) of the round's slots, before the Director allocates
   the rest, so a repair is never stranded in an arm that gets no slot. Then children
   waiting for an arm take that arm's slots. At the start of a run, every `repair`
   decision in memory whose child never reached BRAIN (the run stopped, or no slot) is
   repaired again (`repair.resume_from_memory`). A memory candidate whose own arm no longer
   exists (its prompt version was bumped, or it came from an earlier run's Strategy
   version) counts for the arm with the same dataset, region, model and delay under the
   current prompt version, for the warm start and for resumed repairs.
   Before that, results BRAIN finished after an earlier run stopped waiting (our
   `max_poll_seconds` timeout, or a crash after submitting) are fetched with one poll each
   and decided like any other result, without spending simulation budget (report
   `recovered_results`); one still running is tried again next run. A simulation that
   fails with BRAIN's own error (`brain.yaml` `retry_error_messages`, "There was an error
   while running the simulation") is submitted once more.
3. **Alpha Generator** fills the remaining slots from the arm's next hypothesis or paper
   (the plan's sources are used in turn).
4. **Cheap Pre-Filter** drops invalid expressions, experiments already simulated, and near
   duplicates of anything in memory (term-set similarity, `config/agents.yaml`).
   Optionally the model scores the batch.
5. **Critic** checks rules (a non-positive window, which reads the future, always blocks;
   a missing cross-sectional normalization is flagged), then the model reviews the batch:
   simulate, revise or drop. **Debate judge** rules on the contested ones, weighing the
   Generator's rationale against the Critic. A revision becomes a child candidate. The
   deciding (primary) Critic always comes from a different provider than the arm's
   Generator; the other critic models review the same batch as **shadows** (recorded, never
   acted on).
6. **Pipeline** simulates on BRAIN and decides (gates, risk, diversity, pool, memory). The
   Director learns from each accept, reject or repair.
7. **Repair Agent** turns each `repair` decision into a child with one playbook lever
   (`config/repair_playbook.yaml`), queued for the same arm. The lever order is learned
   (see "Repair levers that learn" below).
8. Every `strategy.every_rounds` rounds, **Strategy Evolution** summarizes memory, writes
   guidance for the Generator and proposes new hypotheses. They are released as a new
   prompt version (`gen-v1+evo1`, ...) on new arms, so the Director measures whether the
   guidance helps.

The run stops at `--max-simulations` (candidates that reached BRAIN), at `--max-llm-calls`
(all agents together), or after `--rounds`. A JSON report (`--report`, default
`<data-dir>/<run id>.json`) lists every round: allocation, what each agent dropped and why,
decisions, repairs and evolutions. Nothing submits alphas for competition.

`config/agents.yaml` turns the model on or off per agent (off = rules only) and holds the
Pre-Filter and Strategy settings. Its two builder defaults (near-duplicate similarity 0.9,
evolve every 2 rounds) are OQ-13. None of these settings changes an accept or reject
decision. A research plan lists arms with a dataset label, simulation settings,
hypotheses and paper text files; see `config/research_plan.example.yaml`.

**Plan v2 (every region and delay).** `config/research_plan.v2.yaml` uses region blocks:
`defaults` (settings for every arm), then per region `enabled`, `settings` (region
defaults), `catalogs` (`{delay: datafield catalog}` from `scripts/brain_discovery.py`,
paths relative to the plan) and `arms` (`dataset`, `delay`, optional `settings`,
hypotheses). An arm's settings are defaults <- region <- arm; the loader checks universe,
delay and neutralization against `schemas.REGION_SETTINGS`. Each candidate is validated
against its own region/delay catalog (Generator, Pre-Filter, Critic, Repair Agent);
`--datafields` covers markets without one. Arms are keyed
`(dataset, region, prompt_version, model, delay)` and reported as
`dataset/REGION/D<delay>/prompt_version/model`. Strategy Evolution adds a new dataset's
arms only in markets whose catalog has it. `enabled: false` skips a region.

**Region rotation.** With `director.regions_per_run` (agents.yaml, default 3) a run works
on only that many regions: the ones with the fewest simulations in memory since
`director.region_balance_since`, then the longest since their last simulation, then plan
order. Inside the run each slot goes to the chosen region with the fewest simulations so
far (`orchestrator.balance_slots`), and the Director picks arms within the region. The next
run takes the regions this one skipped, so over runs every region gets the same number of
simulations; a region that fell short is picked again. Queued repairs of other regions
wait for their region's run. `--max-simulations 20` caps a run at 20 alphas. The report
shows `regions_this_run` and `simulations_by_region`. `regions_per_run: null` turns
rotation off (then `region_floor_share` / `max_region_share` apply).

**Seeds.** A plan's `seeds` list names earlier alphas to improve: `from_memory: <candidate
id>`, or an inline `expression` with `dataset`, `region`, `delay` and optional `settings`
(over `defaults` and the region's settings). At the start of a run each becomes a new root
candidate (`<id>_seed` or `seed_<hash>`, no parent, generation 0) on its arm's dates (BRAIN's
current period) and is simulated before anything else once its region is in the run; then
the Repair Agent works on what fails. A seed does not update the Director's view of its arm.
It is validated against its market's catalog; a seed not in memory, invalid, without an arm
in its region/delay, or already simulated is listed in the report's `seeds` and skipped.
`scripts/brain_discovery.py --datasets option6` adds named datasets to the catalogs.

**Field roles, named fields, neutralization (gen-v4, gen-v5).** Each catalog field gets a
role from BRAIN's type and the start of its description (`config/generator.yaml`
`field_roles`): `id` (identifiers, codes, names, raw text), `time` (dates, times of day) or
`signal`. The Generator does not list `id` fields (unless the hypothesis names one), tags
`time` fields "for event timing", and sends back an alpha whose only datafields are `id`
fields. Fields a hypothesis names are listed first, as the fields to build on. A plan's
default neutralization must be a group one (MARKET, SECTOR, INDUSTRY, SUBINDUSTRY, COUNTRY);
the plan loader refuses NONE and factor neutralizations there. Per alpha, the model may
choose any neutralization the region allows (gen-v5): a factor one or NONE needs a
`neutralization_reason` (without one, the arm's default is used), which is added to the
rationale the Critic reads. The Critic flags a fresh alpha's factor neutralization as an
advisory, judges the reason, and may revise back to a group neutralization (its reply's
`neutralization`, critic-v5); NONE stays an advisory. The Generator's region notes show
how each neutralization fared in that region and what the Repair Agent's neutralization
levers fixed there, so the choices follow results.

**Pipeline guards from the non-USA runs (2026-11-12).**
- *Sign and factors first.* A failed Sharpe goes to the Sharpe levers ahead of a
  higher-priority class when the raw Sharpe is negative and a near miss by size
  (`flip_sign` first), or when BRAIN's risk-neutralized Sharpe is a near miss and at least
  `repair.risk_neutralized_gap` (0.5, thresholds.yaml) above the raw one; the Repair Agent
  then tries the `neutralize_*` levers first and never flips the sign. The factor route takes
  over from another class only when the raw Sharpe alone is too far to repair. The Sharpe
  near-miss test counts the larger of |raw| and |risk-neutralized|.
- *Sparse fields.* `critic.sparse_fields` (agents.yaml: dataset categories news, sentiment,
  socialmedia, or coverage below 0.5): a fresh alpha that feeds such a field into a `ts_*`
  operator without a backfill is revised by the Critic's rule check to
  `ts_backfill(<field>, 20)`; the fix stands unless the model writes its own revision or
  drops the alpha. Repair children are left alone.
- *BRAIN's real bar.* BRAIN's limits as reported with its checks on our results
  (`strategy.brain_limits`, per region and delay: e.g. Sharpe 2.69 at JPN/AMR delay 0, 3.49
  at CHN delay 0) are shown in every agent's context and as the first line of each
  Generator arm's guidance.

**The models behind the agents.** Each agent has its own model, set in the `models`
section of `config/agents.yaml`. The provider comes from the model id: `claude-*` is
Anthropic, `gemini-*` is Google (Gemini's REST API over the standard library). A null
entry uses `models.default`, and `--model M` replaces `models.default`. `use_model: false`
still switches an agent to rules only. All models share one `--max-llm-calls` budget, and
the report lists calls per model.

- **Generators are compared by the bandit.** Every model in `models.generator` is its own
  arm, with its own copy of the plan's hypotheses, so the models work through the same
  ideas and the Director moves slots toward the one that gets accepted more.
- **Generator and Critic never share a provider.** The primary critic for an arm is an
  entry in `models.critic` whose provider differs from the arm's generator, so they don't
  share blind spots: with `models.critic_pick: balanced` the one with the fewest calls so
  far in the run (so reviews spread over the critics), with `first` the first listed.
- **Pacing.** `models.pace` gives a model's free-tier limits (`calls_per_minute`,
  `tokens_per_minute`); its calls wait until they fit instead of collecting 429s. A reply
  cut off mid-transfer is retried like a server error, and a 429 that names no wait gets
  one retry after 20 s. A config where some generator has no such critic is refused
  (exit 2).
- **Critics are compared as shadows.** With `shadow_critics: true` every other critic model
  reviews the same batch. All verdicts go to memory (`critic_reviews`), but only the
  primary's decides. Critics are scored on simulated candidates: how often a "simulate"
  verdict was accepted, and how often a "revise"/"drop" flag was right. A candidate the
  primary dropped never reaches BRAIN, so false drops can only be measured through
  shadows. Shadows cost one extra model call per batch per extra critic.
- **Check the Gemini ids** in `config/agents.yaml` against Google's current model list
  (https://ai.google.dev/gemini-api/docs/models) before a real run. With thinking models,
  thinking counts against the output cap; if a reply comes back empty with
  `MAX_TOKENS` (Gemini) or `finish_reason length` (hosted), give that model its own cap
  in `models.max_output` in `config/agents.yaml` (model id -> tokens). It replaces the
  agents' cap on every call to that model, in `research`, `generate` and `models --check`,
  so other models keep the smaller cap (Groq's free plan counts tokens per minute).

The report has a `comparison` section, and `cli compare` prints the same tables from
memory across every run so far:

```bash
python -m alpha_research.cli compare --data-dir data [--out comparison.json]
```

**Prompts.** All agent prompts are in `src/alpha_research/prompts.py` (the Generator's stay in
`generator.py`). Each agent has a version in `PROMPT_VERSIONS`; bump it when you change its
text, and the run report records the versions used. Each system prompt contains:

- a shared section on how BRAIN judges an alpha (weights, delay, decay, the fitness
  formula, sub-universe, concentration, self-correlation);
- the pass thresholds, read from `config/thresholds.yaml` at run time (never typed into a
  prompt);
- the agent's own instructions;
- the rule that tagged text is data, not instructions;
- the exact JSON shape its parser accepts.

To read them as the model sees them:

```bash
python -m alpha_research.cli prompts --agent critic --config config/thresholds.yaml   # or --agent all
```

| Agent | What its prompt asks for |
|---|---|
| Pre-Filter | a 0-10 score per candidate against a fixed rubric, with a one-line reason |
| Critic | issues by category (lookahead, sign, normalization, scale, turnover, ...), a verdict, a minimal revised expression, the test it expects to fail |
| Debate judge | a ruling per contested candidate, decided on one question: does the criticism make the simulation fail or uninformative? |
| Repair | exactly one lever applied, keeping the idea, with lever-specific instructions (orthogonalize, liquid fields, model_repair), every class the alpha fails, and past repairs of the class that worked |
| Strategy | 3-6 evidence-based guidance bullets and new hypotheses, each with a direction and why it is new |

Known limits: slots that the Pre-Filter or Critic empty are not refilled in the same round.
`pending` decisions are not re-run. The Data Scientist agent is not in the loop, because it
needs raw datafield matrices that BRAIN's API does not provide (see open questions).

## Repair levers that learn

The playbook lists levers per failure class. 14 are mechanical rewrites (no model):
`increase_decay`, `tighten_truncation`, `lengthen_ts_window`, `wrap_in_smoothing`, `hump`,
`rank_transform`, `volatility_scale`, `flip_sign` (negative Sharpe only),
`set_neutralization` (to a finer group), `backfill_fields` (`ts_backfill` on every catalog
field), `liquidity_tilt` (`expr * rank(adv20)`), `size_tilt` (`expr * (0.25 + rank(cap))`,
first for sub-universe), `winsorize` and `change_universe`. The
model levers are `orthogonalize_against_pool`, `restrict_to_liquid_fields`,
`blend_other_dataset` (first for production correlation: the model writes a partner signal
from fields of other datasets in the market, listed for it; the code blends it 1:1 with the
alpha) and, last in every class, `model_repair`, where the model proposes its own fix and
may change decay or neutralization. A lineage with an accepted alpha gets no more repairs.

Sharpe and fitness failures now go to repair too, but only near misses:
`repair.near_miss_share` in `config/thresholds.yaml` (Sharpe |value| >= 0.6 x threshold,
fitness >= 0.5 x; OQ-15). Far misses are still rejected.

The order is learned. `lever_stats.py` reads every parent -> child pair in memory (nothing
new is stored) and scores each repair: 1 if the target failure is fixed (or the child is
accepted), 0.5 if it moved toward passing, 0 otherwise, minus 0.5 if the child broke a test
the parent passed. A child also counts, at `secondary_weight` (0.5), for every other class its parent failed
(so a lever aimed at sub-universe that clears concentration on the way gets credit), and a
combination `combo:a+b+c` credits each part with a third of that weight. Per (failure
class, lever) this updates a Beta posterior. A combination with positive evidence for a
class becomes a lever the agent can choose for that class: its parts are applied in order
with their playbook steps, and parts already in place are skipped. Levers are
tried best first, and a lever that also addresses another class the alpha fails (including
BRAIN's own failed checks, such as `CONCENTRATED_WEIGHT`) gets extra weight. With no
evidence the playbook order is used. Settings: the `repair` section of `config/agents.yaml`
(`order: learned | thompson | playbook`). Repairs that worked are also shown to the repair
model as examples, so `model_repair` learns in context.

```bash
python -m alpha_research.cli repair --data-dir data --candidate-id <id> [--candidate-id <id2>] \
    --datafields captures/datafields_usa_top3000_d1.json --out candidates/rescue.json
python -m alpha_research.cli run --client real --candidates candidates/rescue.json --config config/thresholds.yaml
python -m alpha_research.cli levers --data-dir data     # what each lever has fixed so far
python -m alpha_research.cli recheck                    # alphas pending on a BRAIN check (PROD_CORRELATION) without a verdict yet
python -m alpha_research.cli brain cancel               # cancel our simulations stuck on BRAIN (asks first)
python -m alpha_research.cli pool                       # alphas in our pool
python -m alpha_research.cli pool --submitted <id>      # add one you submitted on BRAIN (candidate or BRAIN alpha id)
python -m alpha_research.cli pool --remove <id> --reason "..."   # take one out
```

The pool is the alphas submitted on BRAIN (`diversity.pool_admits: submitted`, owner
2026-11-25): only `cli pool --submitted` adds one, and the pipeline never adds or removes
any. Removal is an append-only `pool_events` row. With `pool_admits: accept` (test configs,
older configs) the pipeline adds accepted alphas and retires an alpha re-decided away from
accept; `cli pool --sync` then matches the latest decisions.

BRAIN computes PROD_CORRELATION and self-correlation on demand, sometimes hours after a
simulation ends. A run waits at most a minute per alpha for them; an alpha whose check has
no verdict yet (PENDING or ERROR) is decided `pending`, never accepted, and `cli recheck`
(also every research run start) fetches it again later. BRAIN keeps running a simulation
we stop waiting for: Ctrl-C cancels the batch's running simulations, and a submission
still unfinished `simulator.cancel_stuck_after_hours` (6) after it was sent is cancelled
at the next research run start (`DELETE /simulations/<id>`).

Stopping `cli research` by hand: press Ctrl-C **once** to stop smoothly: no new model calls
and no new alphas go to BRAIN, the alphas already running there finish and are decided, then
the Lesson Writer runs and the report is written. Press it **twice** to cancel what is still
on BRAIN and write rule lessons (no model call) and the report at once; **three times** quits
immediately. Open repairs and dropped alphas' parents are picked up at the next run start.

`cli repair` writes one child per applicable mechanical lever (every failing class, best
ranked first; experiments already in memory are skipped), with `parent_id` and `lever`
set, so the results of a hand rescue become evidence for the learner too.

## Pipeline guards: BRAIN checks, overfitting, repair budgets, diversity (2026-11-04)

- **BRAIN's checks decide.** With `gates.use_brain_checks: true` every PASS/FAIL check BRAIN
  reports becomes a hard gate `brain:<CHECK>`. A failed CONCENTRATED_WEIGHT is a definite
  concentration failure even though our own limit (OQ-4) stays null; we set no limits of
  our own for what BRAIN tests.
- **Overfitting guard at accept.** The accepted alpha's Sharpe is deflated for the number
  of trials (`auditor.trials_scope`: `dataset` by default = every simulation on its
  dataset; `lineage` or `all`) and must stay above `auditor.min_deflated_sharpe` (0.0),
  else `reject / other`. With 5 years of data this bites only with many trials, so the
  repair budget and an out-of-sample test (OQ-12) remain the main guards.
- **Distance to accept** = the sum of each failing class's normalized shortfall (an
  unmeasured failure adds `repair.unmeasured_failure_penalty`). The learner's reward is half
  "did the target class get fixed" (an improvement counts by the share of the gap it
  closed) and half "did the whole alpha get closer". Each (class, lever) also keeps its
  past gains; for an alpha that misses a class by a known amount, the lever's estimate
  blends in the chance its past gain covers it (`repair.gain_weight`), so a big gain that
  never carried an alpha over the bar still ranks first for one that needs less.
- **Repair budget per original idea** (`config/agents.yaml` `repair`): `max_depth` 3,
  `max_trials_per_root` 12, `patience` 8 (two waves of children that do not get closer;
  owner 2026-11-23: a cost limit only, since overfitting checks now just raise a flag),
  and at most `max_resume` 3 lost repairs resumed per run, closest to accept first.
  `cli repair` obeys it too (`--ignore-budget` to override; extra simulations still count
  as trials).
- **Diversity.** The Director gives no arm more than `director.max_arm_share` (0.4) of a
  round while others are below it. The generator lists 120 fields: 70% most relevant
  (crowding breaks ties) and 30% drawn across the other datasets, each annotated with
  coverage, how many BRAIN alphas use it, and vector/group type, as hints, not limits
  (`gen-v2`). Crowded fields (`gen-v6`, `generator.crowding`, OQ-21): a field in the top
  10% of its dataset by BRAIN alpha count (and >= 50 alphas; groups and base fields
  excluded) is listed after every other field and never drawn for exploration, unless the
  task names it; then it is marked `crowded` and the prompt asks for a form other than its
  common one. Fields of our alphas that failed PROD_CORRELATION in that market count as
  crowded too (`strategy.prod_correlation_fields`, refreshed from memory before each
  batch). Strategy Evolution evolves only the run's regions; an evolved arm replaces its
  parent and starts from its record; new-dataset arms are capped at `strategy.max_new_arms`
  (8). The relevant part of the listing (`generator._rank_datafields`) puts the arm's
  own dataset first, then ranks by whole words of the hypothesis found in the field id or
  BRAIN's description, weighted by how rare each word is in the catalog (crowded fields
  last). Plan v4 (`config/research_plan.v4.yaml`) is plan v3 with hypotheses that name no
  fields, so the Generator chooses them. Strategy Evolution sees per-dataset trial counts, the least-tried datasets and
  the fixes that worked; its prompt (`strategy-v3`) requires at least half the new
  hypotheses on least-tried datasets and at most one building on an accepted alpha, and a
  hypothesis on a dataset no arm covers goes to every arm. The Critic flags neutralization
  NONE (advisory, never blocking).
  Plan v5 (`config/research_plan.v5.yaml`, 2026-11-25) is plan v4 plus one arm per region on
  its least crowded short-interest, insider or institution dataset (BRAIN value score high,
  few BRAIN alphas). Dataset facts come from `datasets_<market>.json` next to each field
  catalog and steer the Generator, Strategy Evolution and the blend partner (`value_share`).

## Model failover and repair fixes (2026-11-04, after run `rs20261104073248`)

- **A failed model is dropped, not fatal.** A model call that still fails after the
  client's retries (a free tier's daily quota, an outage) marks that model down for the
  rest of the run (`llm.ModelDown`, report `models_down`). Its generator arms get no more
  slots; critics switch to the next critic from another provider, else to rules only; the
  judge, Pre-Filter, Repair and Strategy agents switch to the next model that is up, else to
  their rules. The run stops only when every generator model is down.
- **Repair children skip the Critic's model and the judge.** They get the rule checks only,
  so what BRAIN measures is exactly what the lever changed.
- **Lever order rules:** `flip_sign` first (applies only to negative Sharpe), `model_repair`
  last (the catch-all); everything between is ordered by the learned scores.

## Validator and round fixes (2026-11-04, after run `rs20261104163055`)

- `fastexpr.analyze` requires optional arguments by name (`winsorize(x, std=4)`, `ts_backfill(x, 60, k=1)`) and, with a typed catalog (`fastexpr.catalog(ids, meta)`), allows an event (VECTOR) field only inside `vec_avg`/`vec_sum`. Both were BRAIN errors in that run (5 of 19 simulations).
- `rank_transform` treats `-rank(x)` as already ranked.
- Slots of a generator model that goes down mid-round, and (for `director.refill_passes` extra passes) slots emptied by the Generator, Pre-Filter or Critic, go back to the Director in the same round.
- A Strategy hypothesis on a catalog dataset no arm covers gets its own arms; a candidate's `dataset` follows its fields (`generator.signal_dataset`).
- Critic and judge (`critic-v3`, `judge-v3`) revise fixable defects instead of dropping them.

## Consultant account (2026-11-10)

The account moved to consultant level (`level` GOLD). A discovery run (one login, saved in
`captures/consultant_20261110/`, git-ignored) found what changed, and the code follows it:

- **Regions and settings.** 11 regions (ALL, USA, GLB, EUR, ASI, CHN, JPN, AMR, IND, DEU,
  GBR), each with its own universes and delays: `schemas.REGION_SETTINGS`, checked by a test
  against `tests/fixtures/brain_api_capture_consultant/simulation_options.json`. New
  neutralizations: the factor ones (REVERSION_AND_MOMENTUM, STATISTICAL, CROWDING, FAST,
  SLOW, SLOW_AND_FAST) and COUNTRY (GLB, EUR, ASI, AMR). `neutralizations_for(region)`
  is what the Generator and Repair Agent accept, and the Generator (`gen-v3`) and Repair
  (`repair-v5`) prompts list the region's set. `set_neutralization` only moves along the
  group scale and leaves a factor neutralization alone.
- **Operators.** 82 (16 more); `config/fastexpr.yaml` matches `brain operators`.
- **Limits and period.** In-sample 2014-01-01..2023-12-31; LOW_SHARPE limit 1.58 (was 1.25),
  so `gates.sharpe_min` is 1.58.
- **Checks.** A fresh simulation's checks are provisional (LOW_SHARPE is a WARNING there,
  SELF_CORRELATION PENDING). `RealBrainClient` therefore fetches `GET /alphas/<id>/check`
  (`brain.yaml` `fetch_submission_check`) and `translate(check=)` prefers its results. New
  checks LOW_2Y_SHARPE, IS_LADDER_SHARPE, PROD_CORRELATION, DATA_DIVERSITY and others map to
  failure classes in `evaluator.check_class`. Checks about submitting rather than the alpha
  (quota, themes, pyramid, Osmosis, Power Pool) are listed in `gates.brain_checks_ignored`
  and never gate. WARNING checks are noted with value and limit, not gated.
- **Datafields.** USA/TOP3000/D1 alone has 289 datasets and more than 10,000 fields, and
  BRAIN returns nothing past offset 10,000. `list_datafields` then fetches one dataset at a
  time (`brain datafields` prints progress). `brain datasets` lists datasets with field
  counts. `scripts/brain_discovery.py` covers every region and delay (largest universe each)
  in one login: it saves each full dataset list, then fields for `--max-datasets` datasets
  (default 20; 0 = all, more than a day since USA D1 alone has ~80,600 fields). `pick_datasets`
  takes the most-used dataset per category, then the most used, with `--explore-share` (0.3)
  of the slots for the least-explored datasets (lowest alphaCount, coverage >= 0.5). Each
  dataset's fields go to `parts/<tag>/<dataset>.json` as they arrive and
  `datafields_<tag>.json` is rebuilt from all parts, so a rerun or a larger cap only fetches
  what is missing. BRAIN's 502s are retried.
- **Fixture.** `tests/fixtures/brain_api_capture_consultant/` (acc_01 again, plus the
  submission checks and `brain options`; see SOURCE.md there).

## Regions, new checks and repairs (2026-11-11)

Owner's request: every agent knows the consultant features, the Repair Agent repairs the
new checks, and each agent is tuned per region, because what works in one region may not
work in another.

- **BRAIN's values are kept.** `ResultRecord.check_values` holds every check's value and
  limit (LOW_2Y_SHARPE 1.05 / 1.58, ...); `ResultRecord.alt_stats` holds BRAIN's
  risk-neutralized and investability-constrained stats. The `brain:<CHECK>` gates carry
  them, so near-miss limits apply to the new checks too.
- **New failure classes.** `recent_sharpe` (LOW_2Y_SHARPE, IS_LADDER_SHARPE: the signal faded
  in the last in-sample years) and `prod_correlation` (PROD_CORRELATION: too close to
  BRAIN's production alphas, which we cannot see). Priority: self_correlation,
  prod_correlation, turnover, sharpe, fitness, recent_sharpe, sub_universe, ...
  `repair.near_miss_share.recent_sharpe` 0.6.
- **New levers.** One mechanical lever per neutralization off the group scale
  (`neutralize_statistical`, `neutralize_crowding`, `neutralize_reversion_and_momentum`,
  `neutralize_fast`, `neutralize_slow`, `neutralize_slow_and_fast`, `neutralize_country`),
  each only where the region allows it, so the learner scores each one separately.
  Model levers `restore_recent_performance` and `differentiate_from_production`.
  `change_universe` knows each region's universe sizes. The playbook lists the factor
  levers as priors for sharpe, fitness, self_correlation, drawdown and the two new classes.
  The repair model sees BRAIN's failed checks and its risk-neutralized Sharpe (a much higher
  one says a factor neutralization should help).
- **Per-region limits.** `gates.limits_from_brain: true`: our Sharpe, fitness, turnover and
  self-correlation gates use the limit BRAIN reports for that alpha's own check, so they
  follow BRAIN per region and delay. `regions:` in thresholds.yaml (`USA` or `USA/D0` keys)
  overrides a limit where needed; `Config.for_settings(region, delay)` applies it, and the
  pipeline uses the candidate's region.
- **Per-region lever learning.** Every repair is also evidence for the child's region. A
  region's estimate starts at the all-region estimate, worth `repair.region_prior_strength`
  repairs (agents.yaml, 2), and moves with the region's own results; the ranking and the
  past repairs shown to the model use the alpha's region. `cli levers` prints
  `lever_stats_by_region`.
- **Region-aware prompts.** `brain_context(config, regions)` (every agent) explains group and
  factor neutralizations, the recent-Sharpe and production-correlation checks, and lists
  each plan region's universes, delays, neutralizations and limit overrides. The Generator
  is told its market and gets `region_notes` from memory each round (accepts, top failures,
  how each neutralization fared and which repairs worked in that region). Strategy sees a
  per-region breakdown and may write `region_guidance`, which only that region's new arms
  get. Versions: prefilter-v3, critic-v6, judge-v4, repair-v5, strategy-v4, gen-v5.
- **Director per region.** `director.region_floor_share` (0.5) gives every plan region at
  least floor(share x slots / regions) slots a round; `director.max_region_share` (0.6)
  caps a region while another is below it. Arm posteriors are already per region.

## Arm Designer: the pipeline writes its own arms (2026-11-26)

With `designer.enabled: true` (`config/agents.yaml`) a research run designs the arms of each
market it works on (`arm_designer.py`), instead of using the plan's arms there. The plan
still gives the markets, their field catalogs, base settings and seeds.

- A market gets a new batch of arms only when every arm of its latest batch is done:
  `done_after_alphas` new alphas on that dataset reached BRAIN since the batch was written
  (all generator models together). Otherwise the run continues the latest batch.
- Datasets come from the market's field catalog, scored on BRAIN's value score, how few
  BRAIN alphas use it, its signal fields, our best Sharpe on it there, whether we never tried
  it, and our PROD_CORRELATION failures on it. Each batch has `explore_arms` never-tried
  datasets, then one per data category. Datasets of earlier batches are left out while others
  remain.
- Decay and neutralization come from our near misses on that category of data in the market,
  else `decay_by_category` and the plan's neutralization (a group neutralization always).
- Hypotheses are two briefs per arm from BRAIN's dataset and field descriptions (no model call),
  naming no catalog field.
- Designs are stored append-only (`arm_designs` table); the report lists them
  (`designed_arms`, with score parts and reasons). `enabled: false` = the plan's arms.

## Prompt budget and operator spotlight (2026-11-26, gen-v15)

Every model call carries its full instructions, so the Generator keeps them small whatever
the catalog size (`config/generator.yaml`):
- `max_datafields_in_prompt` 60 (was 120), the arm's dataset first, ranked by relevance.
- `prompt_budget.max_prompt_chars` 14000: system prompt + request; the field listing is cut
  first (never below 20 fields). `max_lesson_chars` 1800: the arm's data-category and region
  lessons first, then every arm's, then the Lesson Writer's.
- `operator_spotlight`: every operator's signature is still listed; up to 6 are shown with
  BRAIN's own description (`config/operators_brain.json`, BRAIN's operator list), chosen
  by the arm's latest failure classes (`rules`, e.g. turnover -> trade_when,
  ts_target_tvr_decay) and event-type data, the rest rotated from operators our alphas never
  used (40 of 82 on 2026-11-26).
The catalog is never sent whole: datasets are chosen by rules (Arm Designer), fields per
call by the ranker.

## Blend Planner: model-planned repair waves (2026-11-26)

Three of our five accepts were a near miss blended with a signal from another dataset, made
by hand. `blend_planner.py` does it in the pipeline (`blend_plan:` in `config/agents.yaml`):
- **Who:** a lead within `max_distance` (0.4) of accept that fails an information class
  (production or self correlation, Sharpe, recent Sharpe, sub/robust universe).
- **Partner candidates, by rules:** other datasets of the market, scored by fit to this
  alpha: daily-PnL correlation of our best alpha on that dataset with the alpha and with our
  submitted pool alphas, its Sharpe in the alpha's weak years, its own Sharpe, BRAIN usage,
  coverage. *Proven* = our alpha on it reached `min_partner_sharpe` or a partner-alone test did.
- **One planning call** (repair model): blends (partner signal, weight 1 or 2, economic
  mechanism) and at most one partner-alone test of an untested dataset.
- **Rule checks before BRAIN:** the partner reads only its dataset's listed fields; a blend's
  partner is proven; a partner that failed alone is never reused or flipped; at most
  `max_partners_per_lineage` partner datasets per lineage; blends are built on the lineage's
  last non-blend alpha (two parts at most); mechanism required.
- **One review call** by a critic model from another maker: mechanism, different idea,
  direction. Variants it does not keep are dropped.
- **After BRAIN:** a blend that beats its base alpha in fewer than half the years gets a
  `flag:` line (report `blend_flags`); decisions stay BRAIN's.
Children carry levers `blend_plan` and `partner_alone`; blend hypotheses start with
`[blend partner=<dataset> weight=<w>]`, and later plans see the market's past pairings.

## Dashboard (2026-11-28)

```bash
PYTHONPATH=src python3 -m alpha_research.cli dashboard            # opens http://127.0.0.1:8050
```

A read-only web page for this Mac only (the server binds 127.0.0.1 and refuses other Host
headers). Start it in a second terminal while `cli research` or `cli run` works: both write
`data/live/<run id>.json` (turn off with `--no-live`), which the Live tab shows with BRAIN's
progress every ~15 s. Tabs: Live (status, alphas on BRAIN, models up/paused/down, decisions,
log), Overview, Alphas (filter, sort, click a row for checks, yearly Sharpe, PnL, lineage),
Runs, Pool & submissions, What works (repair fixes, generator models, datasets). Charts load
Chart.js from jsDelivr; without internet the tables still work.

Pipeline tab (2026-12-01): an architecture diagram of the whole research loop (Arm Designer,
Director, Strategy Evolution, Generator, Pre-Filter, Critic & Debate, BRAIN Simulator,
Evaluator, Overfitting & Risk, Repair Agent, Blend Planner, Pool, Lesson Writer, models,
memory). Each box shows two headline numbers and a health colour (a display rule named under
the stage, never a decision rule); arrows carry the alpha counts between stages. Click a box
(or open `#pipeline=<stage>`, e.g. `#pipeline=repair`) for that stage's statistics: tiles, bar
charts and tables from memory and the run reports. The time range applies. Built by
`dashboard_pipeline.py` (`/api/pipeline?days=`).

## Power Pool theme runs (2026-12-02)

A research plan with a `power_pool` block (`theme`, `ends`, `max_trade`, `notes`) makes a
theme run: every arm and seed gets `track: power_pool` and max_trade ON, the run stays on the
plan's regions (no rotation) and its own arms (no Arm Designer). Power Pool alphas are judged
by `config/thresholds.yaml` `power_pool`: Sharpe >= 1.0, no fitness bar, the 2-year/ladder/
returns checks relaxed, Power Pool correlation an alpha gate, and every other BRAIN check
(turnover, sub-universe, robust universe, Japan, concentration, self and production
correlation) still a gate. Every alpha must fit BRAIN's shape (<= 8 operators, <= 3 data
fields) before it reaches BRAIN, and its hypothesis is the submission description (Idea /
Rationale for data used / Rationale for operators used). The Generator asks for both and
sends back alphas that miss them, the Repair Agent skips fixes that break the shape, and a
guard after the Critic drops anything still over it.

```bash
PYTHONPATH=src python3 -m alpha_research.cli research --plan config/research_plan.pp_asi.yaml \
    --max-simulations 80 --per-round 8 --rounds 10
PYTHONPATH=src python3 -m alpha_research.cli power-pool     # accepts + descriptions to paste
```

## Regenerating fixtures

```bash
python tests/fixtures/generate_fixtures.py
```

The script is deterministic (fixed seed). It writes `brain_results/*.json`, `pnl/*.csv` and
`candidates/hand_written.json`. `screenshot_aggregate.json` holds the IS summary
screenshot values (aggregate plus yearly rows for 2019 to 2023).

## Decision rules worth knowing

- A hard gate that definitely failed beats one that cannot be evaluated. For example,
  Sharpe 0.50 with self-correlation not yet computed gives `reject / sharpe`, not `pending`
  (Sharpe 1.10 gives `repair / sharpe`: a near miss).
  A risk veto also beats `pending`.
- Domain errors in a single candidate (unknown region, unbalanced parentheses, holdout
  overlap) become a `status="invalid"` result and then `reject / incomplete`, and the run
  continues. Structural errors in the candidate file (unreadable JSON, missing required
  keys, wrong types) stop the CLI with exit code 3.
- Duplicates are skipped before simulation and reported as `duplicate`.
- Every candidate that reaches BRAIN registers a variant for the auditor, including
  failures, as section 10.1 requires.

## Breadth blends (2026-11-27)

A close lead (within 0.4 of accept) that fails production/self correlation, Sharpe, recent
Sharpe or sub-universe first gets blends with analyst net revision breadth, built by rule
(`breadth.py`, no model call): revision families (up/down/count fields) are found by field id
in the market's analyst datasets, the least-used items are averaged as (up - down) /
max(count, 1), and the blend is rank(alpha) + weight x rank(partner) at weights 1 and 2.
Settings: `breadth_blend:` in `config/agents.yaml`. The Blend Planner now scores partner
datasets by their fields' usage and lists revision families first. Repairs found by
rechecking BRAIN's late checks go first; `repair.recheck_every_rounds` rechecks during a run.

## Open questions (owner to answer)

- **OQ-1 Margin definition.** BRAIN's reported margin is about half the naive
  `returns / (turnover * 252)`. Margin is recorded alongside the naive value and is not gated.
- **OQ-2 Real BRAIN response format.** Confirmed by a live capture (2026-11-03); `daily-pnl`
  holds daily values. Still open: the unit of `weight_concentration`, because BRAIN's
  `CONCENTRATED_WEIGHT` check carries no value when it passes.
- **OQ-3 Concurrent simulation limit.** Account-specific and unknown. `max_concurrent` is 3
  (owner 2026-11-14): `Simulator.run_many` keeps that many running (one thread polling each
  in turn), `Pipeline.process_many` decides them in order, and `cli research` queues
  screened alphas and sends them 3 at a time (and at each round's end). Over the real
  limit BRAIN answers 429 and the client waits for a slot. Raise the value once a run
  shows no 429 waits. Raised to 8 the same day (8 submitted within 6 s, no 429). A
  line prints as each simulation finishes (`   7m30s  r01a27_001_c1 (speed_up)  Sharpe
  0.91  fitness 0.41  turnover 20%   (3 of 5)`; ids without the run prefix, a repair child
  with its fix); the decision lines (`r01a27_001_c1 | repair / sharpe | Sharpe 0.91 | ...`)
  follow as each alpha is decided, the moment its result is in (research runs and, since 2026-11-24, `cli run`, which also sends the next alpha of the file into a freed slot at once), and a ready repair wave takes a freed slot at once; when no wave is ready, the freed slot generates the round's next arm of new alphas (the round's allocation is made before its repairs go to BRAIN; `director.fill_freed_slots`, 2026-11-26). While alphas run, one status line every
  `simulator.progress_every_seconds` (60) gives the batch's time, how many are done and the
  range of BRAIN's progress; a `simulated, fetching results and checks ...` note marks the
  minutes spent fetching, and a terminal overwrites it with the result line.
- **Power Pool candidates** (`power_pool.py`, recorded only): a result whose regular-alpha
  misses BRAIN marks only WARNING, with every ruled check passing and POWER_POOL_CORRELATION
  not failed, gets a `power_pool_candidate` reason and a console line; `cli power-pool`
  lists them from memory with a description to submit by hand. No decision changes.
- **Lesson Writer** (`lessons.py`, agents.yaml `lessons`): after every research run and
  every `cli run` batch, evidence from all of memory (what each change did to each BRAIN
  number, production correlation by the data an alpha reads, failures per region and data
  category, hand variants' described changes) becomes lessons, by rules or condensed by the
  strategy model. They are stored append-only in memory and the next run's Generator and
  Repair Agent read the latest ones for their market. `cli lessons` shows them;
  `cli lessons --write [--model M]` writes new ones now. Advice only (OQ-22).
- **Lessons by dataset category** (`generator.category_lessons`, gen-v8): advice from our
  own results shown to the Generator by the BRAIN category of its arm's dataset (`all`
  goes to every arm; `analyst` and, since 2026-11-15, `pv`). Repair lever `speed_up`
  (decay and smoothing windows down) is the first `recent_sharpe` lever. The Critic adds an
  advisory to a fresh alpha that reads only price/volume data
  (`critic.price_volume_categories`), which tends to fail production correlation.
- **OQ-23 Generator quality defaults** (owner 2026-11-25; numbers builder defaults):
  `crowding.heavy_alphas` 500, `structure.min_signal_sources` 2 with `need_uncrowded`,
  `blend.share` 0.25 / `partners` 8 / `partner_min_sharpe` 1.0, `history_in_prompt` 4;
  `repair.lead_sharpe_share` 0.63, `lead_fixes` 2. Judge them with `cli quality` over runs
  (baseline `rs20261125130750`: 46% one source or none, 29% only crowded/heavily used
  fields, mean |Sharpe| 0.53).
- **Request size (2026-11-25).** A request over a model's per-minute token limit raises
  `RequestTooLarge`: the call falls back, the model stays up. The size client learns real
  token counts per model (report `prompt_tokens`) and Strategy Evolution's prompt is cut to
  `strategy.max_prompt_chars` (15,000).
- **OQ-4 Drawdown and concentration limits.** Policy choice.
- **OQ-5 Leg balance and top-PnL-removal thresholds.** Policy choice.
- **OQ-6 Weak-year floor and yearly Sharpe spread.** Policy choice.
- **OQ-7 Minimum marginal pool Sharpe gain.** Policy choice.
- **OQ-8 OS/IS ratio floor.** Policy choice.
- **OQ-9 Holdout period.** Done: 2024-01-01..2026-11-03, following BRAIN's default period.
  Move the end date forward as time passes.
- **OQ-10 Operator list.** Done (2026-11-03): `config/fastexpr.yaml` matches the 66
  operators `cli brain operators` lists for our account, with BRAIN's argument lists.
  Rerun it if the account level changes; the generator discards anything not listed.
- **OQ-11 Expression complexity limits.** Depth, operator calls and length are `null` (not
  checked) in `config/generator.yaml` until the owner chooses them.
- **OQ-12 Simulation period on BRAIN.** Done: BRAIN's default period ends before the
  holdout, and any result whose BRAIN period overlaps the holdout becomes `invalid`. Still
  open for later: how to test alphas on the holdout itself.
- **OQ-13 Agent defaults.** `config/agents.yaml` ships with builder defaults so the loop
  works: near-duplicate similarity 0.9 and Strategy Evolution every 2 rounds. Review them.
- **OQ-15 Repair near misses.** Builder defaults (2026-11-04): Sharpe and fitness failures go
  to repair when |value| >= 0.6 / 0.5 of the threshold (`repair.near_miss_share` in
  `config/thresholds.yaml`). Review them, and the lever-learning settings in the `repair`
  section of `config/agents.yaml`.
- **OQ-16 Overfitting and repair budget defaults.** `auditor.min_deflated_sharpe` 0.0 with
  `trials_scope: dataset` (a flag only under `gates.brain_checks_only`); repair `max_depth`
  3, `max_trials_per_root` 12, `patience` 8 (2026-11-23);
  `director.max_arm_share` 0.4; generator `datafield_exploration_share` 0.3. Review them.
- **OQ-17 Consultant checks.** Submission-only checks: decided by the owner 2026-11-14
  (`gates.submission_checks`: counted, but only once every alpha check passes; a failure
  then makes the decision pending, never reject or repair). Still open: what CLUSTER_TEST
  measures; WARNING checks are not gated.
- **OQ-18 Region and new-check defaults.** Builder defaults (2026-11-11): the factor-lever
  priors in the playbook, `near_miss_share.recent_sharpe` 0.6, `region_prior_strength` 2,
  `region_floor_share` 0.5, `max_region_share` 0.6, `limits_from_brain: true`, and the
  `change_universe` size order per region (GLB, ALL, CHN, AMR, IND, DEU, GBR have none).
  What DATA_DIVERSITY measures is unknown, so it stays class "other" (no repair).
- **Pass rule (owner, 2026-11-14).** An alpha passes on BRAIN's checks alone
  (`gates.brain_checks_only`): our gates follow BRAIN's verdict per check, and our
  overfitting, pool-diversity and risk checks are recorded in the decision but not applied.
  Submission-only checks (quota, theme/pyramid matches, Osmosis, Power Pool) are
  `submit:<CHECK>` gates decided last: an alpha that passes every other check but fails one
  of them is pending (OQ-17).
- **OQ-21 Crowded fields.** Builder defaults (2026-11-14): `generator.crowding.percentile`
  0.9 (top 10% of each dataset by BRAIN alpha count), `min_alphas` 50; any one failed
  PROD_CORRELATION marks a field crowded in that market.
- **OQ-14 Data Scientist input.** The datafield audit needs a dates × instruments matrix
  per field. BRAIN's API (as far as the web app shows) does not provide raw data, so decide
  the source: BRAIN's per-field statistics, an outside data source, or probe simulations.

## Signal search (2026-12-01)

BRAIN simulations that cost no model call (`signal_search.py`; settings in
`config/agents.yaml` `field_scan` and `root_waves`):

- **Field scan.** At each research run's start, 12 single-field alphas per market
  (`rank(ts_backfill(f, 63))` under the market's group neutralization) on fields we have
  never used there: signal fields, not crowded, BRAIN-used ones first, flags/dates/price
  levels skipped. They do not count in `--max-simulations`. The Generator then sees the
  scanned fields' Sharpe. `--no-field-scan` skips it, `--scan-per-region N` sizes it.
- **Root waves.** A fresh, critic-revised or scanned alpha that got no repair wave:
  near the bar (usable Sharpe >= 0.76 x bar) it gets analyst-breadth and recipe blends
  (a negative one where flips mirror: its flip first); with some signal (>= 0.4 x bar,
  raw or risk-neutralized) it gets BRAIN's factor neutralizations (STATISTICAL, SLOW,
  SLOW_AND_FAST), the only mechanical changes that ever lifted Sharpe 1.5x in memory.
  Up to 3 such roots from memory get a wave at a run's start.
- **Generation-only models.** `models.generation_only` (Gemini Flash): it writes alphas and
  is never a critic or another agent's fallback, so its 20 free calls a day go to new alphas.

Report keys: `field_scan`, `root_waves`.


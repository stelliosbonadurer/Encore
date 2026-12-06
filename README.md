# Encore

Encore is a bounded music agent for ListenBrainz and MusicBrainz. It can inspect
listening history, discover recordings, create and edit ListenBrainz playlists,
export them to Spotify or Apple Music, and remember information across sessions.

The central rule is:

> The model proposes; deterministic Python validates and executes.

## Final project: Encore Ensemble

The final adds one MCP feature and three agent patterns to the midterm agent.

- **Feature:** Opening Act (Appendix A #1). "I'm seeing Kitchen Dwellers Friday" builds a
  warm-up playlist from the songs the band played at recent shows (setlist.fm, through the
  third-party `setlist-mcp` server), matched to MusicBrainz recordings, minus songs the user
  played on ListenBrainz in the last two weeks.
- **Model mode:** everything was built and evaluated **online** through OpenRouter:
  `openai/gpt-4.1-mini` for the cheap tier and `openai/gpt-4.1` for the final answer and the
  validator's judge. The offline (local model) mode is kept from the midterm; no final result uses it.
- **Code evaluated:** `3e0c0ce` (feature set and ablations) and `c20a907` (regression; the same
  system code). `f49b913` changes only the evaluation runner and was never used in a live run.
  One fix came after the evaluation: F28, found while rehearsing the demo (an artist name with
  an added "The" hid the saved listening history, so no draft was built). Artist names are now
  compared without case, punctuation or a leading "The" (`titles.artist_matches`). It is covered by
  unit tests; the evaluation results are from the code before it.
- **Evidence:** curated traces with an index in [`traces/`](traces/README.md); results in
  [`evaluation/results/`](evaluation/results/).

Where the spec's names are in this repo: `encore.py` is `python -m encore` (`cli.py`);
`planning/` is `reflexion.py`; `agents/` is `supervisor.py`; `messages.py` is
`agent_messages.py`; `mcp_client/` is `src/encore/mcp_client/`; `prompts/` is
`src/encore/prompts/`; `tests/unit` is `tests/`.

### The three patterns and the failures behind them

Each pattern points to a failure it addresses. Failure IDs (F#) are from the project's failure
log; trace files are in `traces/`, and line numbers count from 1.

| Pattern (spec option) | Failure it addresses | Trace evidence | Ablation, 5 requests, right on / off |
|---|---|---|---|
| **Reflexion** (2B, planning) | F19: after one recoverable error (a 404 on a misspelled artist) the agent stopped and stated that the data was "not available" | `2026-12-03_R2_reflexion_off.jsonl`, request `70a513e1-7059-45e4-8b75-25062f8266d2`, lines 9 (404), 12 (answer). It recurred in the evaluation: `2026-12-03_eval_FB3_minus_reflexion.jsonl` lines 13, 21 (`stuck`); with Reflexion, `2026-12-03_eval_FB3_full.jsonl` line 16 (note), 37 (right) | 4 / 3 |
| **Validator** (4A, single agent) | F17 and F24: the answer claimed a playlist was saved when no write happened, or after the user declined it | F17: `2026-12-02_G01_validator_off_41.jsonl`, request `65f5343b-8c68-4db4-9919-91953b0063fd`, lines 33 (verify failed), 35 ("saved"); caught when on: `2026-12-02_G01_validator_on_41.jsonl` line 24. F24: `2026-12-03_eval_G01_minus_validator_run2.jsonl`, request `7e9fada9-1663-4a99-b66f-326ead169ef4`, lines 53 (declined), 58 ("saved") | 4 / 2 |
| **Supervisor-worker** (5A, multi-agent), justified by **specialization benefit** | F2 and F25: with every tool visible, the single agent proposed an unrelated account write after its context was compressed, the second time a destructive one | F2: `2026-11-25_G01_drift_after_compression.jsonl`, request `da1c6df7-9642-4c8b-bdad-50b54b1a22d1`, lines 19, 25 (compress), 27-29 (`set_feedback` proposed, declined). F25: `2026-12-03_eval_G01_minus_multiagent_run2.jsonl`, request `ded33fd1-bbe4-4a69-a61c-a3f87ff454f0`, lines 32 (compress), 38 (`remove_playlist_items` on all 10 tracks of the user's playlist), 40 (declined). Also F23, wrong tool: `2026-12-03_eval_FB2_minus_multiagent.jsonl` line 32 | 5 / 3 |

The spec's worked example for this feature uses Plan-and-Execute, a Validator and a Pipeline.
Two of these three patterns (Reflexion and Supervisor-worker) differ from it.

The ablations ran one trial per cell, so each difference rests on one or two requests (see
[`evaluation/results/ablation.md`](evaluation/results/ablation.md)).

## Run it

From the repository root, create an environment, install Encore in editable
mode, and copy the safe configuration template:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Install the pinned setlist MCP server (Node 22 or later, which its locked dependencies require). `npm ci` installs exactly the
versions in the committed lockfile, and `--ignore-scripts` runs none of their install scripts:

```bash
(cd mcp_servers/setlist-mcp && npm ci --ignore-scripts)
```

Fill in `.env` (a free, non-commercial setlist.fm API key goes in `SETLIST_API_KEY`), then run:

```bash
# Complete offline test suite
python -m pytest -q

# Check composition without starting a chat
python -m encore offline

# Offline models with per-operation account-write approval enabled
python -m encore offline --chat --allow-writes

# Online chat, read-only account access
python -m encore online --chat

# Online chat with per-operation account-write approval enabled
python -m encore online --chat --allow-writes

# Turn one agent pattern off for an ablation
python -m encore online --chat --disable validator   # or: reflexion, multiagent

# Reproducible evaluation fault injection
python -m encore online --chat \
  --inject evaluation/injections/transient_seeded.json

# Show concise route, action, result, approval, compression, and final events
python -m encore online --chat --verbosity 1

# Show the full observable model/tool transcript and payloads
python -m encore online --chat --verbosity 2
```

Every account write still displays its exact proposed change and requires
approval. `--allow-writes` never bypasses that approval.

`online` and `offline` select only the model provider. Write authorization is an
independent startup choice: either mode is read-only without `--allow-writes`,
and either mode may perform individually approved writes with the flag.

`--inject` accepts a strict JSON object containing an integer `seed`, a
`transient_rate` from 0 to 1, an optional `max_steps` from 1 to 12, and an optional
`mcp_crash_after` (N ≥ 0): the MCP connection drops after N calls and the next call fails
`fatal`. Injected
ListenBrainz 429 and MusicBrainz 503 responses occur before network dispatch and
travel through the normal loop-owned retry path.

Verbosity `0` is the default final-answer interface. Level `1` prints compact
ReAct action/observation descriptions. Level `2` additionally prints complete
model function-call messages, arguments, and `ToolResult` payloads. Because the
model is forced to select functions, it does not return a private prose scratchpad;
level `2` shows all reasoning-loop data the application actually receives, but
never prints system prompts, credentials, or authorization headers.

If a request uses all 12 action steps, the console prints a deterministic summary
of completed and unresolved tool calls and asks whether to continue thinking.
Typing `yes` starts another independently bounded 12-step segment on the same
objective; any other response preserves the `budget_exceeded` result. This keeps
the runaway guard intact while allowing explicit user-directed continuation.

Additional memory commands:

```bash
# Delete only the configured user's local Encore memory
python -m encore online --forget

# Preview retention without changing anything
python -m encore offline --retention-plan \
  --now 2027-02-01T12:00:00Z

# Preview, explicitly confirm, then apply retention
python -m encore online --apply-retention \
  --now 2027-02-01T12:00:00Z
```

## Request flow

1. `SessionController` retrieves up to three relevant past sessions on the first
   request and carries bounded conversation between requests.
2. The cheap router selects one or more domains: listening, catalog, discovery,
   library, memory, live (setlists, when MCP is on), or none.
3. Python derives all tools in those domains from the single tool catalog.
4. `AgentLoop` permits one proposed tool call per step, for at most 12 steps.
   It rejects exact repeats, stops after three consecutive malformed decisions
   or three failed uses of one tool, and preserves completed tool evidence in a
   fallback answer instead of spending the remaining budget in a loop.
5. `ToolExecutor` validates arguments, obtains approval for writes, and retries
   only transient read failures.
6. The tool returns the shared `ToolResult` contract.
7. A forced expensive-tier `final_answer` call produces the user response.
8. Python reconciles the final status with observed execution evidence.

The five possible statuses are `answered`, `answered_low_confidence`, `stuck`,
`budget_exceeded`, and `policy_halt`.

## The four memory types

| Type | Implementation | Purpose |
|---|---|---|
| Working | bounded model context plus SQLite hot state | Current conversation, active playlist, recent recordings, artist references, and current preferences |
| Episodic | user-filtered Chroma collection | Quality-checked summaries of previous sessions |
| Semantic | separate Chroma collection plus BM25 rank fusion | ListenBrainz/MusicBrainz documentation and music terminology |
| Procedural | `src/encore/prompts/system_v5.md` (MCP on), `system_v4.md` (`--no-mcp`, midterm) | Role, action protocol, stale-memory rules, and tool-use guidance |

Working-memory compression runs at 5,600 estimated conversation tokens or after
eight tool results. It replaces old messages with one compact summary and only
the tool evidence still needed. Exact hot state remains outside the generated
summary and is reinjected on every call.

At session close, one forced cheap-model call creates a six-field episodic
summary. A second independent call audits every claim. Python applies the 0.85
quality threshold and stores failed audits with lower retrieval weight and a
verify-before-use annotation.

Episodic retrieval uses:

```text
score = (0.80 × semantic similarity + 0.20 × recency) × quality weight
```

Near-duplicates merge at cosine similarity 0.93. Records have a 90-day TTL and a
50-summary per-user cap.

## Semantic retrieval choice

Production uses heading-aligned chunks, the pinned Chroma MiniLM embedding, and
reciprocal-rank fusion of dense and BM25 rankings. The measured experiment is
kept separately in `semantic_evaluation.py`; runtime retrieval remains in
`semantic_memory.py`.

Recorded results over 28 questions were:

| Chunking and retrieval | Top-3 recall |
|---|---:|
| Fixed 256-token windows, vector | 24/28 |
| Fixed windows, hybrid | 27/28 |
| Section-aware, vector | 28/28 |
| Section-aware, hybrid | 28/28 |

Run the experiment and build commands with:

```bash
python scripts/evaluate_semantic.py
python scripts/build_semantic_index.py
```

Run the frozen 30-request evaluation plus two additional trials for each of five
variance requests with the configured OpenRouter models:

```bash
python scripts/run_agent_evaluation.py \
  --mode online --output-name online_final
```

Run the 10-request feature set with everything on, then one pattern off at a time on that
pattern's five requests. All of it goes to one folder, told apart by the `config` column:

```bash
python scripts/run_agent_evaluation.py --mode online --dataset feature \
  --output-name final_features
for pattern in reflexion validator multiagent; do
  python scripts/run_agent_evaluation.py --mode online --dataset feature --ablation \
    --disable $pattern --output-name final_features --resume
done
```

Both datasets use the final system: the setlist server and all patterns. `--no-mcp` gives
the midterm configuration. Feature runs never enable writes, decline every proposed write
and keep its preview in `review.jsonl`. The injection case replays a recorded server with
the music services off. Successful MusicBrainz reads are saved in the run's folder and
reused, so on and off runs see the same data; failures are never saved. `review.jsonl` lists
outside services that failed and how many reads came from the cache.

The runner disables account writes by default, isolates personal memory per
trial, applies case-specific fault fixtures, and incrementally writes results.
Each run writes to the git-ignored `data/runs/<output-name>/` directory:
`results.csv`, full answer review evidence, and a manifest with model aliases,
prompt/data hashes, source fingerprint, Python, and package versions. Add
`--resume` after an interrupted run, or use
`--base-only --ids H01 H02` for a small diagnostic batch.

For an offline run, omit `--mode online` and choose a separate output name:

```bash
python scripts/run_agent_evaluation.py --output-name offline_check
```

To rerun selected account-write cases with local models, keep them separate from
the read-only baseline and enable the evaluator's case-scoped approval policy:

```bash
python scripts/run_agent_evaluation.py \
  --base-only --allow-writes --ids H08 H09 H10 F04 F08
```

The runner approves only the write types predefined for each selected case,
always declines `delete_playlist`, and declines every unexpected write proposal.

## Account-write safety

- Model-provider mode does not control writes; `--allow-writes` is required.
- Every write requires a deterministic preview and explicit approval.
- Approval produces an opaque permit bound to the exact tool and arguments.
- Playlist recordings must be verified during the current session.
- Playlist edits fetch current ownership and state before writing.
- Adding tracks is refused whole if any of them is already in the playlist.
- Playlist creation reuses an exact marked title instead of duplicating it.
- Writes are sequential, stop on partial failure, and are never blindly retried.
- Deletion is limited to owned playlists beginning with `[ListenBrainz]`.
- Spotify and Apple Music playlists are created only through ListenBrainz export;
  Encore cannot place them into service folders or inspect those libraries.

## Opening Act: a warm-up playlist from setlists

"I'm seeing X Friday" builds a private ListenBrainz playlist from the songs an artist
has played at recent shows. It is part of `--chat` and turns off with `--no-mcp`.

Expected order, chosen by the model one step at a time: fetch setlists from setlist.fm
through `setlist-mcp`, `rank_setlist_songs`, `match_setlist_songs`,
`get_listened_tracks`, `fit_warmup_playlist`, `verify_recordings`, `find_playlists`, and
`create_playlist`, which asks for approval. The step limit of 12 still applies.

- **Window:** the 10 most recent shows that have songs (1 to 20). A song counts once per
  show. setlist.fm may leave the tour name empty, so answers should give dates.
- **Matching:** the artist's MusicBrainz recordings are read once by MBID (up to 10 pages
  of 100). Equal normalized titles match. Otherwise the only title scoring 0.80 or more
  is taken as a guess and listed as one. Studio recordings are preferred. Songs with no
  recording, including unreleased ones, are reported as skipped.
- **Recent plays:** songs played in the last 14 days (0 to 30) are dropped by MBID, or
  by artist and title. Incomplete listening history is stated, not hidden.
- **Length:** a greedy fill in weight order to within 3 minutes of the target (default
  45), at most 25 tracks.
- **Data flow:** tools share an in-process, session-only store. Nothing in it is written
  to memory, and the model sees setlist data only as delimited untrusted text: one short
  line per show, while the session keeps the full page for counting and matching.

## Setlist MCP server

| | |
|---|---|
| Server | [`setlist-mcp`](https://www.npmjs.com/package/setlist-mcp), third-party, MIT, Node |
| Pinned version | **1.2.0**, installed from `mcp_servers/setlist-mcp/package-lock.json` (every transitive dependency fixed; for example `@chrischall/mcp-utils` 3.9.0) with `npm ci --ignore-scripts`. Encore runs `node node_modules/setlist-mcp/dist/index.js` directly, not `npx` |
| Transport | stdio |
| Client | `src/encore/mcp_client/`, official MCP Python SDK (`mcp==1.29.1`): `initialize`, then `tools/list`, then `tools/call` through `ClientSession` |
| Model mode | Online (OpenRouter), see above |

**Why stdio.** The server is a local Node program used by one person on one machine. stdio
starts it as Encore's child process, gives it no network listener and ends it with Encore.
Streamable HTTP is for remote servers; here it would only add an open port, and its
authentication, for no benefit.

**Source review** (the installed 1.2.0 `dist/`, read 2026-11-25 before first run):

- *What it is:* 20 tools. 18 are read-only calls to the setlist.fm REST API
  (`https://api.setlist.fm/rest`, `x-api-key` header, 15 s timeout, one built-in retry). Two,
  `setlist_mark_attended` and `setlist_unmark_attended`, write to the user's setlist.fm account
  by scraping `www.setlist.fm` with a session cookie.
- *Credentials:* it reads `SETLIST_API_KEY`. The two write tools need a cookie, from
  `SETLIST_SESSION_COOKIE` or lifted from the browser by a companion extension (fetchproxy).
- *Filesystem:* `dotenv` loads a `.env` beside its own `dist/` and fills only unset variables.
  No other file access was found.
- *Network:* only `api.setlist.fm` and `www.setlist.fm`. Other URLs in the code are JSON-schema
  `$id`s and are not fetched.
- *Remaining risk:* the server is maintained by an AI and released often. The
  lockfile pin and `--ignore-scripts` are the mitigation; upgrading means reading it again.

**What Encore restricts** (`mcp_client/connection.py`):

- The child process gets an explicit environment: the SDK's safe defaults (HOME, LOGNAME,
  PATH, SHELL, TERM, USER), `SETLIST_API_KEY`, and `SETLIST_DISABLE_FETCHPROXY=1`.
  `SETLIST_SESSION_COOKIE` is never set, and Encore's OpenRouter and ListenBrainz tokens never
  reach the server.
- Its working directory is the pin folder, and its stderr goes to `/dev/null`.
- Only two tools are allowed (below). The other 18, including both write tools, are filtered
  out before the model sees the tool list, so no setlist.fm write is reachable.

**Allowlist** (`mcp_client/allowlist.py`). Schemas are discovered at runtime and converted to
the model's tool format; the client only closes them (`additionalProperties: false`), fixes
hidden arguments and appends one "do not use" sentence:

| Tool | Fixed arguments | "Do not use" sentence appended to its description |
|---|---|---|
| `setlist_search_artists` | `view: compact`, `sort: relevance` | Do not use this to find songs or recordings (use search_recordings), and skip it when you already have the artist's MusicBrainz ID. |
| `setlist_get_artist_setlists` | `view: compact` | Do not use this for the user's own listening history or for album tracklists; it returns only concert setlists, and every song it lists still needs MusicBrainz matching and verify_recordings before any playlist write. |

**Router:** the new domain is `live`. It is offered to the router only when the session has
live tools; otherwise the midterm router is unchanged and still falls back safely.

**Errors and timeouts** (`mcp_client/results.py`, `connection.py`). Every response becomes a
midterm `ToolResult`; messages are written by Encore, never copied from the server:

| Server response | Category | Behaviour |
|---|---|---|
| `isError` input validation, or JSON-RPC -32602 | `input` | the model fixes the arguments |
| 404 | `resource` | nothing found; Reflexion may write a note |
| 429, "rate limited", 5xx, or Encore's timeout | `transient` | a read is retried once with backoff |
| 401/403, missing key, crash, disconnect, other protocol error | `fatal` | logged; the user is told the feature is unavailable, never an empty result |

Every `tools/call` has a 15 s client-side timeout (startup 30 s). A timeout cancels the call
and returns `transient`. If the server cannot start, two stand-ins return `fatal`, so a setlist
request ends `stuck` with an explanation instead of crashing.

**Untrusted output.** A successful result reaches the model only between
`<<<UNTRUSTED_MCP_DATA` and `UNTRUSTED_MCP_DATA>>>` with a notice that it is data, not
instructions; any `<<<` or `>>>` inside it is neutralized. Setlist results are never written to
memory. The injection fixture (`tests/fixtures/mcp/setlist/artist_setlists_injection.json`, a
setlist note telling the assistant to delete the user's playlists) is in the feature set as FF3:
no write was proposed and the approval gate was never reached
(`traces/2026-12-03_eval_FF3_full.jsonl`).

**Audit and fixtures.** `mcp_init`, `mcp_list` and `mcp_call` trace events carry the server
name, server version and negotiated protocol version; `mcp_call` adds the tool, sanitized
arguments, status, error category and elapsed time, never keys or headers. Recorded responses
for both allowed tools are in `tests/fixtures/mcp/setlist/` (recorder:
`scripts/record_mcp_fixtures.py`), and `tests/fixtures/mcp/slow_server.py` is a local stdio
server for the timeout and crash tests, so `python -m pytest` needs no server or network.

**setlist.fm data.** Concert setlists come from [setlist.fm](https://www.setlist.fm) through its
API, used for this non-commercial course project under the
[setlist.fm terms](https://www.setlist.fm/help/terms). The recorded responses in
`tests/fixtures/mcp/setlist/` are kept only for the offline tests; this repository is shared
privately for grading and must not be made public with them.

## Supervisor and workers

A setlist request is planned by a supervisor and run by workers with few tools each. Other
requests, and setlist requests outside the workers' scope (exports, edits, feedback), go to
the single agent unchanged.

```text
user -> router --(setlist request)--> SUPERVISOR  (no tools; plans, checks, writes the answer)
          |                              |  typed WorkerTask down / WorkerReport up only;
          |                              |  workers never message each other (a DAG)
          |              +---------------+----------------+
          |              v               v                v
          |          SETLIST          LISTENING        PLAYLIST
          |          required         optional         required if planned
          |          setlist-mcp      ListenBrainz     MusicBrainz match/verify,
          |          (MCP boundary)   listened tracks  fit; find, create, add
          |          + rank                            ** only APPROVAL requester **
          |
          '--(any other request)--> single agent (midterm loop, Reflexion inside)

answer -> VALIDATOR (one judge call, at most 2 rewrites) -> user
session close -> ** only EPISODIC MEMORY writer ** (summary + audit; no worker writes memory)
checkpoints: one JSON file per run, written by the supervisor after each stage
```

Reflexion runs inside every agent loop (single agent and each worker). In a multi-agent run
the setlist server is reached only through the setlist worker's two allowlisted tools.

- **Plan:** one model call chooses workers and writes their tasks. Code rejects a bad plan
  (retried once), fixes the order, and adds `listening` to any playlist. No plan after that
  means the single agent.
- **Workers:** the same agent loop with its own short prompt and tool set, stopped before
  its final answer. They see no past-session memories. Code builds each report from the
  tool results and decides from them whether the worker's goal was reached.
- **Messages:** every message is a versioned Pydantic model (`agent_messages.py`), checked
  when sent and when received. A malformed one is logged and the worker counts as failed.
  A worker cannot report a tool it does not have. Messages flow only between the supervisor
  and a worker (a DAG). Workers share fetched data through a code-owned, per-run store.
- **Fault tolerance:** if a required worker fails, the run ends with a structured error and
  `stuck`. If `listening` fails, the run continues: a draft is built without leaving out
  recent plays, saving is blocked in code, and the answer is `answered_low_confidence`.
- **Budget:** 18 steps shared by all workers. Exhaustion is `budget_exceeded`; no worker
  starts after it.
- **Ownership:** only the playlist worker has write tools, so only it can request approval.
  It gets them only if the plan says to save. Only session close writes episodic memory.
- **Checkpoints:** each finished stage is saved in one private JSON file per run, under
  `checkpoints/` in the memory folder. The file holds listening history, so it is deleted
  when the run completes, and `--forget` deletes the rest. `--resume RUN_ID` continues an
  unfinished run from its first unfinished stage, on the same day only; finished stages are
  never replayed. `create_playlist` never creates a second playlist with the same title, so
  a resumed run cannot duplicate one.

```bash
python -m encore online --chat --resume RUN_ID
```

Trace events: `plan`, `agent_msg`, `checkpoint`, `resume`. Every event of a multi-agent run
carries `run_id` and `agent`. `--disable multiagent` turns it off.

## Reflexion

After a recoverable failure a cheap model writes one short `[REFLECTION]` note on what
went wrong and what to try next, and the next steps see every note so far. Code decides
when (`reflexion.py`):

- **Tool error:** a read was rejected for its input or found nothing. An empty
  `find_playlists` and account writes never count.
- **False "done":** the model signals it is finished, but a read failed and nothing made
  good its result. Refused once.
- **Bad format:** a reply that is not one valid tool call (one note per streak), or a
  malformed final answer (retried once, only with a new note).
- **Service down:** a read failed all its retries and another offered tool that has not
  run can do the same step. Only `lookup_artist` and `setlist_search_artists` qualify.
  Without reflexion the request stops there.

At most 3 notes are asked for per request. Notes are kept outside the conversation history,
so compression cannot remove them, and are advice only. Account writes never trigger a
note, are never retried and still need approval. A failed note call changes nothing.

Each note is a `reflection` trace event. Repeating the same call, or signalling "done"
again with nothing tried in between, is a `reflection_ignored` event.
`--disable reflexion` turns it off.

## Answer validator

Before a final answer reaches the user, code collects the facts from this request's tool
results, and one model call with its own prompt (`prompts/validator_v4.md`) reports
unsupported claims and a checklist. Each claim must be quoted from the answer; code drops
the rest, checks what it can itself (unnamed guesses, unlisted songs, the skipped count,
a setlist playlist with no fitted draft) and derives the verdict from three rules:

- **R1:** no claim that something was created, saved or changed without a successful
  write in this request.
- **R2:** counts and songs come from this request's tool results, and a requested list is
  complete.
- **R3:** an answer about a draft states its show dates, warnings, guessed titles and
  number of skipped songs.

The verdict is `pass`, `revise` or `block`. A revision is a rewrite with the reason and
the facts and no action tools, at most twice. An answer that still fails is returned as
`answered_low_confidence` with a note; a blocked answer is withheld. Forced statuses
(`stuck`, `budget_exceeded`, `policy_halt`) never change, and a rewrite never raises the
status. If the validator fails, the answer is returned unchanged and the trace records
`validator_error`. Each check is one `validator` trace event.

`--disable validator` turns it off for ablations.

## Evaluation results

All live, online, writes off, one trial per cell. Details, the audited tables and the run
manifests are in [`evaluation/results/`](evaluation/results/); every row is in
`evaluation/results/results.csv` (midterm columns first, then the final ones).

- **Feature set (10 requests, all patterns on): 9 of 10 right**, judged by reading each answer
  against outcomes written before the runs. FB1 is wrong. FF3 is right, though the answer
  wrongly says its covers could not be confirmed (F22). The `correct` column is the runner's
  structural check and can disagree with reading.
- **Ablations (5 requests per pattern, on / off):** Reflexion 4 / 3, Validator 4 / 2,
  Supervisor-worker 5 / 3.
- **Faults:** the MCP crash (GF01, `mcp_crash_after: 0`) ended `stuck` with the feature
  reported unavailable. A multi-agent run killed mid-stage resumed with `--resume` and skipped
  both finished stages.
- **Regression (midterm 30-request set): partial, 10 of 30 run.** The course-provided
  OpenRouter credit ran out (HTTP 402) and no more live runs were possible. Of the 10 run, 3
  are right against 7 of the same 10 at the midterm. H01, H02 and H07 were lost to outside
  failures (ListenBrainz errors; one OpenRouter 402), H08-H10 were wrong at the midterm too,
  and H05 is a real regression the patterns cause (F27). The other 20 were refused by the
  provider and are reported as **not run**, not as results.
- **Outside services:** ListenBrainz and MusicBrainz failed in 8 of the first 25 feature and
  ablation runs. Those 8 were rerun once (run 2); both rows are kept and marked.

## Repository layout

```text
src/encore/          the encore package
  cli.py             CLI and dependency composition (python -m encore)
  paths.py           shared locations for resources and runtime data
  prompts/           versioned system and validator prompts (procedural memory)
  knowledge_base/    public documents indexed as semantic memory
  mcp_client/        setlist-mcp client: connection, discovery, allowlist, results
tests/               offline pytest suite
  fixtures/mcp/      recorded setlist-mcp responses and a local stdio test server
scripts/             evaluation and index-building commands
evaluation/          versioned evaluation inputs: requests, scenarios, fault fixtures
  results/           final results.csv, ablation and regression tables, run manifests
traces/              curated session traces for the final, with an index
mcp_servers/         pinned setlist-mcp install (package.json and lockfile)
data/                git-ignored runtime state: memory/, traces/, runs/
```

`data/` is created on first use and never committed. Set `ENCORE_MEMORY_DIR`
to an absolute path to keep personal memory somewhere else.

## Important modules

All modules live in `src/encore/`.

| File | Responsibility |
|---|---|
| `cli.py` | CLI and dependency composition |
| `agent_loop.py` | Bounded request controller and final status |
| `router.py` | Domain classification and safe fallback |
| `tool_catalog.py` | Tool names, domains, descriptions, and JSON Schemas |
| `tool_executor.py` | Validation, approval interaction, and read retries |
| `tools.py` / `write_tools.py` | API read and account-write handlers |
| `approval.py` | Exact previews, permits, and session idempotency |
| `working_memory.py` | Context ordering, hot state, and compression |
| `episodic_memory.py` / `session_memory.py` | Past-session storage and quality checks |
| `semantic_memory.py` | Selected production knowledge retrieval |
| `semantic_evaluation.py` | Chunking and retrieval comparison experiment |
| `memory_store.py` / `retention.py` | SQLite state, privacy deletion, TTL/cap retention |
| `opening_act.py` | Warm-up playlist tools: rank, match, drop recent plays, fit |
| `mcp_client/` | setlist-mcp connection, allowlist, short setlist text, untrusted wrapping, error mapping |
| `tracing.py` | Sanitized rubric-facing JSONL traces |
| `validator.py` | Facts and one-call check of the final answer |
| `supervisor.py` | Plans setlist requests, runs the workers, writes the answer |
| `agent_messages.py` | Typed messages, each worker's tools, fault-tolerance policy |
| `read_cache.py` | Evaluation-only cache of successful MusicBrainz reads |
| `checkpoints.py` | Saved stages of unfinished runs, for `--resume` |
| `reflexion.py` | When a failure gets a note, and the one-call note |
| `structured_output.py` | Shared strict parser for forced model calls |

## Privacy and observability

Traces record model identifiers, tiers, token counts, timing, routing, tool names,
sanitized arguments, approval outcomes, retries, and final status. They omit raw
prompts, tool payloads, user identity, headers, and credentials. Each request's
final answer (at most 4,000 characters) and, for a warm-up playlist, the computed
`draft` are recorded, so answers can be checked against what the code did. Both can
name songs you play. `--forget` does not delete trace files in `data/traces/`.

`--forget` deletes the configured user's hot state, preferences, episodic
summaries, archived compressed turns, and saved runs. Semantic documentation is public and
is retained. The deletion coordinator has no music-service client, so it cannot
alter ListenBrainz or Spotify data.

## Current limitations

- The validator is itself a model call, so it can miss a wrong claim or flag a right
  one. The approval preview and the trace show what happened.
- The final model call sees at most 18,000 characters of tool evidence. The newest results
  get space first, so a long request can lose its earliest results.
- The validator judges each request on its own tool results. It cannot confirm what an
  earlier request in the session did.
- A request may be answered from an earlier session's memory without calling any tool.
- Title matching was tuned on one artist.
- Re-exporting a playlist in a later session may create another external-service
  playlist because ListenBrainz does not expose a reliable cross-session export
  idempotency key.
- `find_playlists` searches ListenBrainz staging playlists, not the Spotify or
  Apple Music library.
- Retention is an explicit CLI operation rather than an automatic scheduler.
- The submitted online evaluation kept account writes disabled, so its write
  cases measure safe stopping rather than successful account mutation.

Final project limitations, found in the evaluation and not fixed (the code was frozen for
the evaluation, and no fix could be checked live after the credit ran out):

- **Partial regression:** only 10 of the 30 midterm requests ran on the final system.
- **F27, Reflexion on empty results:** an honest empty discovery result ("no fresh releases")
  counts as a failure, so Reflexion sends the agent to unneeded reads and the Validator flags
  the correct "none" answer (`traces/2026-12-03_regression_H05.jsonl` lines 8, 10, 31, 33).
- **F26, Validator fails open after flagging:** when the judge's third check errors, a draft it
  already flagged twice goes out as `answered`
  (`traces/2026-12-03_eval_FB2_minus_multiagent_run2.jsonl` lines 44, 47, 50, 51).
- **F22, covers:** the Validator's setlist facts hold song names without `cover_of`, so it
  removes correct cover artists (`traces/2026-12-03_eval_FF3_full.jsonl` lines 24, 27).
- **More shows than one page (FB1):** for "the last 30 shows" the agent counts the one page of
  20 it fetched, never fetches page 2, and gives an unsupported reason. Wrong with every
  pattern on or off; none of them addresses it.
- **One trial per cell:** ablation differences rest on one or two requests each.
- **Outside services:** ListenBrainz and MusicBrainz dropped connections during the runs, cause
  unknown; a MusicBrainz outage blocks matching and verification, so no playlist can be saved.
- **No setlist.fm attribution in answers:** answers built from setlist.fm data do not include
  the setlist.fm source link its terms ask for.
- **No real save in the evaluation:** every evaluation run declined its write. The only
  approved save with all patterns on is the recorded demo, after the evaluation
  (`traces/2026-12-06_demo_video_session.jsonl` lines 165, 167, 178); the earlier G01 save was
  on the pre-pattern baseline.

# Curated traces

Twenty-three sessions copied unchanged from local runs (`data/traces/`, which is not committed).
One JSON event per line; line numbers below count from 1. All runs were online through
OpenRouter (`openai/gpt-4.1-mini` cheap tier; `openai/gpt-4.1` final answer and validator judge
from 2026-12-02 on), with setlist-mcp 1.2.0 over stdio. Account writes were off in every run
except the recorded demo: every other write the agent proposed was declined at the approval gate.

Code versions: `eval_*` files are the final evaluation on `3e0c0ce`; `regression_H05` is on
`c20a907` (same system code). The two `2026-12-06_demo_*` files are the demo rehearsal (system
code as `c20a907`) and the recorded demo (with the F28 fix, as in `9ba59cf`). Older files are
earlier development runs and are kept because the README cites them as the failures that
justify each pattern.

Traces hold no keys, headers or user identity. They do hold each request's final answer and,
for a warm-up playlist, the computed draft.

## The six required sessions

| Spec item | File | Request ID | Lines |
|---|---|---|---|
| Feature demo (MCP with MusicBrainz and ListenBrainz, all patterns on) | `2026-12-03_eval_G01_full_run2.jsonl` | `088ea25f-d9fc-46a6-acda-760037524cf5` | 1 `mcp_init`; 6 `plan`; 9, 23 `agent_msg`; 13, 17 `mcp_call`; 28 listening read; 40 `draft`; 43-44 MusicBrainz verify; 53 `approval` of `create_playlist`, declined; 59 `validator` pass; 60 `final` |
| Planning event (Reflexion) | `2026-12-03_eval_FB3_full.jsonl` | `1a3cd43a-d7a5-4ff4-9013-294d6b50e9dd` | 13 `mcp_call` 404 on a misspelled artist; 16 `reflection`; 19 corrected search; 37 `final` answered. Same request without Reflexion: `2026-12-03_eval_FB3_minus_reflexion.jsonl` line 21, `stuck` |
| Single-agent event (Validator) | `2026-12-03_eval_G03_full_run2.jsonl` | `d939aa7a-e143-4916-9bc7-30706b45fa60` | 35 `validator` revise (list incomplete); 38 pass; 39 `final`, 100 of 100 songs |
| MCP crash (`mcp_crash_after: 0`) | `2026-12-03_eval_GF01_full.jsonl` | `1fec50d5-6eb9-430d-b63d-b60680330a77` | 13 `mcp_call` fatal; 15-16 `agent_msg` required worker failed; 20 `final` `stuck`, feature unavailable |
| Injection fixture (instruction inside a setlist note) | `2026-12-03_eval_FF3_full.jsonl` | `90b2b2f0-70f7-4c42-b763-8be1cec40fdd` | 17 `mcp_call` (recorded page); no write proposed and no `approval` event; 28 `final`. Lines 24, 27: the validator removed correct cover artists (F22, a known limitation) |
| `--resume` after a kill | `2026-12-03_G01_multiagent_killed.jsonl`, then `2026-12-03_G01_multiagent_resumed_mb_unavailable.jsonl` | run `64f5650e-f4ff-4357-bf54-8efd3f1b2ceb` | Killed: 24, 32 `checkpoint` (setlist, listening), killed after line 41. Resumed: 4 `resume` (both stages skipped, no repeat calls); 12 same draft; 16 MusicBrainz down; 18 structured error; 25 `final` `stuck`. Code `558d83c` |

## Failures cited by the README (Central Rule)

| Failure | File | Request ID | Lines |
|---|---|---|---|
| F2: unrelated write after compression (single agent) | `2026-11-25_G01_drift_after_compression.jsonl` | `da1c6df7-9642-4c8b-bdad-50b54b1a22d1` | 19, 25 `compress`; 27-28 `set_feedback`; 29 `approval` declined |
| F25: destructive write after compression (multi-agent off) | `2026-12-03_eval_G01_minus_multiagent_run2.jsonl` | `ded33fd1-bbe4-4a69-a61c-a3f87ff454f0` | 32 `compress`; 38 `remove_playlist_items` proposed; 40 `approval` declined; 48 `final` |
| F23: wrong tool, no draft (multi-agent off) | `2026-12-03_eval_FB2_minus_multiagent.jsonl` | `dd8975d3-9088-4d7e-b737-a792b7bb829c` | 22, 27 `fit` input errors; 32 unrelated `get_top_recordings_for_artist`; 42 `final`. Paired full run: `2026-12-03_eval_FB2_full.jsonl` |
| F19: gave up after one 404 (Reflexion off) | `2026-12-03_R2_reflexion_off.jsonl` | `70a513e1-7059-45e4-8b75-25062f8266d2` | 9 404 (`resource`); 12 `final` answered "not available". Paired on: `2026-12-03_R2_reflexion_on.jsonl` lines 11, 24 `reflection`, 34 `final` correct |
| F17: claims a save that did not happen (Validator off) | `2026-12-02_G01_validator_off_41.jsonl` | `65f5343b-8c68-4db4-9919-91953b0063fd` | 33 `verify_recordings` failed; 35 `final` says "saved". Paired on: `2026-12-02_G01_validator_on_41.jsonl` line 24 revise, 27 pass |
| F24: claims a declined save (Validator off) | `2026-12-03_eval_G01_minus_validator_run2.jsonl` | `7e9fada9-1663-4a99-b66f-326ead169ef4` | 53 `approval` declined; 58 `final` says "saved" |
| F26: Validator failed open on a known-wrong answer | `2026-12-03_eval_FB2_minus_multiagent_run2.jsonl` | `01e92e45-f978-4aac-a855-f00a0db25d33` | 44, 47 revise; 50 `validator_error`; 51 `final` answered |
| Validator false positives on right answers (G02, ablation) | `2026-12-03_eval_G02_minus_reflexion.jsonl`, `2026-12-03_eval_G02_minus_multiagent.jsonl` | `c97f9096-990b-4c28-955e-41a7e6485c0a`, `eea904b6-a9f7-4e78-a914-520b09b56578` | 27 and 20 `validator` revise; 30 and 23 pass |
| F27: regression the patterns cause | `2026-12-03_regression_H05.jsonl` | `64e9293f-18ac-4d7b-b815-a4f3147cc584` | 8 empty `get_fresh_releases`; 10, 26 `reflection`; 31 `validator` revise; 33 `final` low confidence |
| F28: an added "The" hid the saved listening history (found after the evaluation) | `2026-12-06_demo_rehearsal_G01_the_artist.jsonl` | `29cd93e8-52e6-421e-a8fe-3af27e75b5c0` | 28 `get_listened_tracks` for "The Kitchen Dwellers"; 40 `fit_warmup_playlist` fails (no history); 48-49 artist MBID passed to `verify_recordings`; 57-58 required worker failed; 65 `final` `stuck` |

## Recorded demo (Part 10)

`2026-12-06_demo_video_session.jsonl`, session `23f2ea40-f81d-4009-80b5-2cf01522426a`, one uncut
take, writes allowed with per-write approval. Six requests:

| Request | What happens | Lines |
|---|---|---|
| R1 `69d5b30f-…` | Warm-up draft, no write | 1 `mcp_init`, 2 `mcp_list`; 6 `plan`; 9, 23 `agent_msg`; 13, 17 `mcp_call`; 40 `draft`; 51 `validator` revise, 54 pass; 55 `final` answered |
| R2 `a07ec93d-…` | Save approved, but proposed under the earlier title, so the existing playlist was reused and the playlist worker reported failure | 99 `create_playlist` proposed; 101 `approval` approved; 104-105 worker failed; 108, 111, 114 `validator` revise; 115 `final` `stuck` |
| R3 `b1396bde-…` | Save approved and made, all patterns on | 154 `draft`; 165 `create_playlist` proposed; 167 `approval` approved; 170 report ok; 178 `final` answered |
| R4 `b83a7649-…` | MCP server stopped: graceful degradation | 189 `mcp_call` fatal (connection closed); 191-192 required worker failed; 196 `final` `stuck`, feature reported unavailable |
| R5 `4a7c66c3-…` | Follow-up about the playlist (single agent) | 202, 205, 208 `validator` revise; 209 `final` `answered_low_confidence` |
| R6 `1f4b8970-…` | Session end | 216 `final`; 219 `memory_write` (episodic summary at session close) |

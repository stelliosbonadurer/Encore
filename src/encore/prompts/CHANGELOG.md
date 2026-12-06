# Prompt changelog

## Prompts kept in code

Four helper calls from the midterm keep their prompts as strings next to the code that uses
them; they are not separate files here:

| Call | Where |
|---|---|
| Router (domain classifier) | `router.py`, `ROUTER_PROMPT` |
| Working-memory compression | `working_memory.py`, `COMPRESSION_SYSTEM_PROMPT` |
| Session summary | `session_memory.py`, `SUMMARY_SYSTEM_PROMPT` |
| Summary audit | `session_memory.py`, `QUALITY_SYSTEM_PROMPT` |

- Router, final project: adds the `live` domain line and a sentence that an "I'm seeing X
  Friday" playlist needs live plus listening, catalog and library. Both appear only when the
  session has the setlist tools, so the midterm prompt is unchanged with `--no-mcp`.
- The other three are unchanged since the midterm.

## supervisor_v3

- A worker is chosen by having a task; the separate worker list is gone. With v2 the model
  listed the playlist worker with an empty task, code rejected that, and the retry invented one.

## supervisor_v2

- The playlist worker only for a wanted playlist or draft. In the first live runs v1 chose it
  for "just list them, don't make a playlist".

## supervisor_v1, worker_setlist_v1, worker_listening_v1, worker_playlist_v1

- Added the supervisor's planning prompt and one short prompt per worker (Part 5).

## reflexion_v2

- Correct the failed call first; no listening, feedback or playlist reads unless the request
  is about them. In the first live run v1 suggested the user's recent listens after a
  misspelled artist name.

## reflexion_v1

- Added the reflexion note's own prompt. Used only by the note call after a failure.

## validator_v4

- Removed the `song_list_complete` check: it flagged an honest answer that could list
  nothing, and a top-five answer. Code compares the list with the facts instead.

## validator_v3

- Replaced the first check with `presents_a_playlist_or_track_plan`, so code can flag a
  playlist that has no draft behind it. v2 passed a 3-hour "draft" with no fitted draft.
- A played song may be named only as played.

## validator_v2

- Replaced the free verdict with findings (each quotes the answer) and a checklist, from
  which code derives the verdict. In the first live runs v1 flagged a correct answer while
  stating that no rule was broken, and passed a draft answer without its guesses.

## validator_v1

- Added the answer validator's own prompt: rules R1 (account changes), R2 (counts and
  songs) and R3 (draft disclosures), and the pass, revise and block verdicts.
- Used by the validator call only; the system prompt versions below are unchanged.

# System prompt changelog

## v5

- Added the setlist warm-up workflow, with counting and drafts owned by tools.
- Added no-export-unless-asked for setlist playlists.
- Shortened several v4 rules without changing their meaning, to stay under 700 words.
- Used only when the MCP feature is on. `--no-mcp` and the midterm evaluation use v4.

## v4

- Added measured no-repeat and early-finalization rules for successful reads.
- Added an explicit one-pass playlist workflow from discovery through export.
- Added clarification guidance for underspecified recommendations.
- Added resource-absence guidance to prevent repeated equivalent searches.

## v3

- Defaulted playlist creation and editing to the Spotify export workflow unless
  the user explicitly requests Apple Music or ListenBrainz only.
- Clarified the ListenBrainz staging, MBID verification, and per-write approval
  sequence, while keeping feedback writes scoped to ListenBrainz.
- Added rules against duplicate preference writes and user-facing memory internals.

## v2

- Added the one-tool-per-step and explicit `final_answer` action protocol.
- Added failure honesty and a rule against silently repeating declined writes.
- Kept approval, retry, and termination authority in deterministic application code.

## v1

- Added the initial role, deterministic safety boundaries, stale-memory rule,
  and distinction between episodic and semantic retrieval.

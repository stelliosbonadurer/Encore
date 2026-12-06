# Regression: midterm 30-request set on the final system (partial)

**Status: 10 of 30 run. The other 20 were not run.** The course-provided OpenRouter credit ran
out: on 2026-12-06 a resume of the remaining 20 was refused by the provider (HTTP 402,
insufficient credit) on every model call. Those rows say nothing about Encore and are not in
`results.csv`; no further live runs were possible.

Configuration: the final system (setlist server and all patterns on), `openai/gpt-4.1-mini`
cheap tier, `openai/gpt-4.1` final answer, writes off, code `c20a907`, 2026-12-03 local time (12-04
UTC). The midterm baseline was 21 of 30 (`gpt-4.1-mini`, no MCP, no patterns), so both code
and model changed and a difference is not attributable to one of them.

## The 10 that ran: 3 right, against 7 of the same 10 at the midterm

| Request | Midterm | Final | Why |
|---|---|---|---|
| H01 | right | not judged | ListenBrainz HTTP 500 |
| H02 | right | not judged | ListenBrainz HTTP 0 (no response) |
| H03 | right | right | |
| H04 | right | right | |
| H05 | right | **wrong** | **F27, a regression the patterns cause** (below) |
| H06 | right | right | |
| H07 | right | not judged | OpenRouter HTTP 402 on the final model call |
| H08 | wrong | not judged | MusicBrainz down (3 of 3 recordings); wrong at the midterm too (account setup missing) |
| H09 | wrong | not judged | ListenBrainz HTTP 0; wrong at the midterm too |
| H10 | wrong | not judged | MusicBrainz HTTP 0; wrong at the midterm too |

The drop of 4 among these 10 (7 to 3) is more than the spec's 2, so it is explained here:

- **Outside failures (3):** H01, H02 and H07 were right at the midterm and were decided this
  time by a failed service. Each needed one rerun, which the credit stop prevented.
- **F27 (1):** in H05 ("fresh releases"), `get_fresh_releases` found none, an honest empty
  result. Reflexion counts every "not found" as a failure, so it wrote a note and sent the agent
  to two unneeded listening reads; the Validator then flagged the correct "none" answer, which
  ended `answered_low_confidence` (`traces/2026-12-03_regression_H05.jsonl` lines 8, 10, 26, 31,
  33). Not fixed: the code was frozen for the evaluation.

## Not run (20)

B01-B10 and F01-F10. They were attempted on 2026-12-06, and every model call was refused with
HTTP 402. The refused rows are kept outside the repository as a record of the attempt, never as
results.

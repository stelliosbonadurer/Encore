# Final evaluation results

All runs were live and online (OpenRouter: `openai/gpt-4.1-mini` cheap tier, `openai/gpt-4.1` final
answer and validator judge), with setlist-mcp 1.2.0 over stdio and account writes off: every
proposed write was declined and its preview kept. One trial per cell. Each run's manifest
(`manifests/`) records the dataset hash, models, prompt hash, git revision and package versions.

| File | What it holds |
|---|---|
| `results.csv` | Every row: the feature set and ablations (33 rows) and the partial regression (10 rows) |
| [`ablation.md`](ablation.md) | Feature set per request and configuration, the ablation table, Validator false positives |
| [`regression.md`](regression.md) | Midterm 30-request set on the final system: 10 run, 20 not run, and why |
| `manifests/` | One manifest per run (feature set: first pass and reruns; regression) |

Inputs are in `evaluation/`: `feature_requests.json` (the 10 feature requests and the
ablation subsets, frozen 2026-12-03 before any run), `opening_act_golden.json`,
`agent_requests.json` (midterm set). Curated traces are in [`traces/`](../../traces/README.md).

## results.csv columns

The 15 midterm columns come first, in their order (`request_id` … `latency_s`), then the 10
final ones the spec lists (`config` … `overrides`), then two added by hand on 2026-12-06:

- `config`: `full` (all patterns on), or `minus_reflexion`, `minus_validator`, `minus_multiagent`.
  Feature rows have IDs G01-G03, GF01, FH4, FB1-FB3, FF2, FF3; regression rows H01-H10.
- `run`: `2` marks a rerun of a run-1 row that an outside service spoiled. Both rows are kept.
- `correct`: the runner's structural check (status and required or forbidden tools). It cannot
  read the answer text.
- `correct_by_reading`: the answer read against the outcome written before the runs. **The
  README and the tables use this column.** Blank means not judged: an outside service failure
  decided the row, so it says nothing about Encore.
- `service_failure`: the outside service that failed in that row (from the runner's review
  file), or blank.

`correct` and `correct_by_reading` disagree in 7 rows, all where the tool rules pass but the
text is wrong: FB1 (three configurations), G03 without the Validator, FB2 without multi-agent
(both runs) and G01 without the Validator run 2 (a false "saved" claim, F24).

H03, H04 and H06 were read on 2026-12-06. H03's recording MBID is the one the midterm run
returned; H04's relationships could not be rechecked against the tool result, because traces
do not store tool payloads.

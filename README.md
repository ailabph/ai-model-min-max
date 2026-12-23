# ai-model-min-max

I started this out of curiosity. I want to see which model and effort level gives me the best balance of intelligence, speed, and cost, and how that changes over time.

I track benchmark results from Artificial Analysis, OpenRouter, and Vals AI. I also track OpenRouter provider prices as a separate series. I keep dated snapshots and generated rankings locally. [Benchmark source plan](docs/plans/benchmark-source-collection.md) · [OpenRouter model catalog](https://openrouter.ai/api/v1/models)

## Methodology

1. I start with the Artificial Analysis Intelligence Index, estimated minutes per benchmark task, and estimated USD per task. A model variant needs all three to rank. A reported zero cost counts as zero. [Artificial Analysis methodology](https://artificialanalysis.ai/methodology)
2. I scale each metric from 0 to 1 across the eligible variants. Intelligence uses `(value - min) / (max - min)`. Time and cost use `(max - value) / (max - min)`, so faster and cheaper score higher. A metric with the same value for every variant gets 0.5.
3. I average those three values with equal weight and multiply by 100. Ties favor higher intelligence, shorter task time, lower cost, and then alphabetical model label.

I compare raw metrics across dates because each snapshot has its own min and max. OpenRouter prices are listed per million tokens and tracked separately from the benchmark estimates.

## Reusable scripts

Run these from the repo root with Python 3.10 or newer. The scripts use the standard library.

| What I want to do | Command |
| --- | --- |
| Import an authorized export of current reasoning models | `python3 scripts/import_artificial_analysis.py leaderboard-export.csv` |
| Rank the latest Artificial Analysis snapshot | `python3 scripts/rank_models.py` |
| View the top 10 Claude variants | `python3 scripts/show_rankings.py --developer Anthropic --top 10` |
| Capture prices for the five tracked OpenRouter models | `python3 scripts/snapshot_openrouter.py` |
| Compare two dates after both snapshots exist | `python3 scripts/compare_snapshots.py 2026-12-05 2026-12-06` |

The importer also accepts a saved Artificial Analysis v2 models JSON file with `--output`. Use `--captured-at` when the export omits its date. The ranker and viewer accept `--input` for custom filenames.

OpenRouter snapshots go in `data/snapshots/openrouter/`. Repeat `--model ID` to choose models or routes, and use a new `--output` path for another capture on the same date. For comparisons, replace the example dates with two dates you've captured and use `--source` to focus on one data source.

## Benchmark collection

I keep raw captures, provenance, and normalized observations under `results/collections/`. Each benchmark gets its own ranking, with comparable timing and cost definitions within each group. OpenRouter reports model generation time, Artificial Analysis estimates Intelligence Index task time, and Vals shows test duration. I use raw quality, cost, and time to compare successive captures. [OpenRouter export schema](https://openrouter.ai/api/v1/datasets/exports/README.md) · [Artificial Analysis methodology](https://artificialanalysis.ai/methodology) · [Vals methodology](https://www.vals.ai/methodology)

| What I want to do | Command |
| --- | --- |
| Capture OpenRouter benchmark results | `python3 scripts/snapshot_openrouter_benchmarks.py` |
| Capture OpenRouter search benchmark lanes | `python3 scripts/snapshot_openrouter_benchmarks.py --dataset search-benchmark-lanes` |
| Check my Artificial Analysis API access | `python3 scripts/snapshot_artificial_analysis.py --check pro` |
| Capture Artificial Analysis models | `python3 scripts/snapshot_artificial_analysis.py --tier pro` |
| Rank the latest OpenRouter benchmark capture | `python3 scripts/rank_collection.py rank --latest openrouter/benchmark-leaderboard --top 10` |
| Rank the latest OpenRouter search benchmark lanes | `python3 scripts/rank_collection.py rank --latest openrouter/search-benchmark-lanes --top 5` |
| Rank the latest full Vals Index capture | `python3 scripts/rank_collection.py rank --latest vals-ai/vals-index-overall --top 10` |

Artificial Analysis live collection uses my account's `AA_API_KEY` environment variable. The free tier can supply intelligence and cost. For a three-metric ranking I use task time from the full endpoint or a matching authorized export. I keep the API data local and follow the provider's attribution and raw data deletion terms. [Artificial Analysis API docs](https://artificialanalysis.ai/data-api/docs) · [Data Platform Terms](https://artificialanalysiscdn.com/legal/ProDataPlatformTerms.pdf)

Use `free` in both Artificial Analysis commands to select the free endpoint. Use `--import-export path/to/export.csv --captured-at <ISO-timestamp>` to import an authorized local CSV as its own capture.

For Vals I enter selected rows in a local CSV or use an authorized export. I record the Index version, board date, and view with the import. If browser capture becomes practical and Vals permits it, I can revisit the Firefox option. [Vals Index](https://www.vals.ai/benchmarks/vals_index)

For example, a manually entered CSV with `Model,Accuracy,Cost / Test,Tokens / Test,Duration / Test` can be imported like this. I keep the `%` suffix under `Accuracy` or use `accuracy_pct` for bare percentage values. I replace the version and timestamps with those from my capture.

```sh
python3 scripts/import_vals.py path/to/vals.csv --view overall \
  --source-url https://www.vals.ai/benchmarks/vals_index \
  --index-version 2.2 --board-updated 2026-12-03 \
  --captured-at 2026-12-05T09:50:35Z --capture-method manual
```

To compare two captures from the same dataset, I pass the two capture directories and choose a private output file.

```sh
python3 scripts/rank_collection.py compare "$older_capture" "$newer_capture" \
  --output results/collections/comparisons/model-changes.csv
```

I run the OpenRouter leaderboard collector daily from the collection checkout. The published snapshot date controls which capture is current, so importing an earlier date leaves the latest view on the newer snapshot. A repeated manifest keeps the existing capture in place.

The live collectors need a Python installation with trusted CA certificates. On macOS I can use `SSL_CERT_FILE=/etc/ssl/cert.pem` if my Python installation lacks a CA bundle. I run the offline collector tests with `python3 -m unittest discover -s tests`.

I use `scripts/score_roles.py` to shortlist benchmark evidence and score exact configurations against frozen references. `scripts/score_pilot.py` evaluates paired ticket runs from a local attempt log. [Scoring workflow](docs/plans/multi-source-scoring.md#run-the-scoring-workflow)

### Min-max canvas

`scripts/build_minmax_canvas.py` builds one HTML page with frontier, budget, and role picks. The layout is in `templates/minmax-canvas.html`. Role tests, weights, and the quality gate are in `templates/minmax-roles.json`.

```sh
python3 scripts/build_minmax_canvas.py --new-notes results/YYYY-MM-DD/canvas-notes.json
python3 scripts/build_minmax_canvas.py \
  --tiers results/YYYY-MM-DD \
  --models results/collections/artificial-analysis/html-snapshot/YYYY-MM-DD-models-raw.csv \
  --notes results/YYYY-MM-DD/canvas-notes.json \
  --output .agents/canvas/canvas.html
```

The tiers directory needs `frontier.csv` and `budget.csv`. Fill in every note before the second command. The build stops on a missing note or an output that is not Git-ignored.

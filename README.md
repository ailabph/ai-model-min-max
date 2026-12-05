# ai-model-min-max

I started this out of curiosity. I want to see which model and effort level gives me the best balance of intelligence, speed, and cost, and how that changes over time.

I use the Artificial Analysis leaderboard for benchmark data and OpenRouter for provider prices. I keep my dated snapshots and generated rankings locally. [Artificial Analysis leaderboard](https://artificialanalysis.ai/leaderboards/models?reasoning=reasoning) · [OpenRouter model catalog](https://openrouter.ai/api/v1/models)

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

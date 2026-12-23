# Multi-source min-max scoring proposal

December 5, 2026

I want a shortlist of model, effort, and serving configurations for each agent role. I’d use the public benchmarks to narrow the field, then measure how the strongest candidates perform on my own tasks. [Collection and storage plan](benchmark-source-collection.md)

## What each source contributes

| Source | Evidence for the score |
| --- | --- |
| Artificial Analysis | The Intelligence Index provides a broad quality signal. Its cost and estimated task time apply to the Index workload. [Benchmark methodology](https://artificialanalysis.ai/methodology) |
| OpenRouter | GPQA Diamond gives a reasoning signal. τ²-Bench Airline gives a tool-use signal. Each benchmark reports model generation time and cost by model and route. Search lanes add task-specific evidence when the role needs search. [Export schema](https://openrouter.ai/api/v1/datasets/exports/README.md) |
| Vals AI | The overall and individual benchmark results show quality, cost, and reported duration on task suites. The reasoning-effort chart gives accuracy and cost on matched tasks. [Vals Index](https://www.vals.ai/benchmarks/vals_index) · [Timing methodology](https://www.vals.ai/methodology) |

## How I’d combine them

1. **Match configurations.** Map each row to a specific model release and the source’s actual effort label. Verify aliases against source IDs. Fix the serving route or routing policy for each candidate before scoring. Use quality, cost, and time from the same observed row. A documented default route can be a candidate when that is the route I’d use. Where route or effort is unspecified, use the row as benchmark evidence for the model shortlist.
2. **Normalize within a comparable benchmark.** Set the quality floor first and take reference bounds from comparable configurations that clear it. Freeze the bounds and transformation for each benchmark version, harness, and cost and timing basis. Score each metric from 0 to 1 and flag values clipped to the endpoints. Check whether the shortlist changes when the full comparable cohort sets the bounds. I’d also test log scaling for cost and time against the linear baseline. If I use it, `log1p(value / scale)` preserves genuine zeros with a fixed positive `scale` in the same unit as the metric. Keep raw values visible. Set a clipping threshold before scoring, then revisit the bounds when that share of rows clips. Start a new score series when the benchmark version or scoring rules change.
3. **Gate on quality, then weight for the role.** Set a relevant quality floor before ranking for economics. Within each benchmark, take a weighted average of the normalized quality, speed, and cost scores. I’d start the coder view with the existing trial weights of 50% quality, 20% speed, and 30% cost. Combine benchmark scores using the evidence weights fixed for the role. Give each benchmark one weight and account for overlapping task suites when assigning weights.
4. **Show coverage.** Choose the benchmarks, required metrics, and weights before scoring. Show coverage by benchmark and metric, whether the effort and route match, and the source dates. For the model-level shortlist, choose one representative row per model and benchmark by a rule set in advance. Keep its quality, cost, and time together. Label evidence from different or unspecified effort levels as mixed-effort. Publish a composite score only for exact configurations with the same required coverage. Treat a benchmark with a missing required metric as a coverage gap. The Vals effort chart’s accuracy and cost can help choose settings for a timed trial.

## First trial

I’d start with **GPT-6.2 Sol High and GPT-6.2 Astra Xhigh** for coding. Both configurations get the same tickets, starting commits, agent harness, tool access, and retry budget. I’d pair the runs by ticket, start each run in an isolated checkout, and judge outcomes against the same checks. Each independent repeat starts fresh.

- [ ] Fix the ticket count, independent runs per ticket, acceptance checks, and minimum acceptance rate before starting the trial. Among configurations that meet the floor, compare acceptance rate first, spend per accepted task second, and elapsed time per accepted task third. Set a practical margin for each metric and move to the next metric only when the difference falls within the current margin.
- [ ] Run both configurations on every ticket. Record first-attempt acceptance, attempt count, elapsed time, billed spend, and final acceptance after retries.
- [ ] Report acceptance rate and the paired outcomes, including cases where exactly one configuration passed. For spend and elapsed time per accepted task, divide the totals across all runs, including failures and retries, by the count of accepted runs. Leave per-accepted values blank when the count is zero.
- [ ] Compare the public benchmark ordering with the paired trial ordering. Report the trial size and call the result inconclusive when none of the three metrics separates the configurations by its preset margin. Use a larger trial across more configurations to calibrate the weights.

I’d carry the same approach to orchestration, review, and daily help once I have a repeatable way to judge each role’s work. Orchestration needs completed handoffs and correct tool use. Review needs issue detection with a false-positive check. Daily help needs accurate answers to routine questions and summaries. I’ll keep the public benchmark evidence and my measured trial outcomes visible in the scorecard.

## Run the scoring workflow

I use `scripts/score_roles.py` with a local JSON spec that lists the role weights, benchmark definitions, and candidate settings. The script’s `--help` shows the spec format. Each benchmark has its own quality floor in its published units. I enter aliases by exact source and model ID after checking that they refer to the same release.

```sh
python3 scripts/score_roles.py shortlist --spec "$role_spec" "$capture_a" "$capture_b"
python3 scripts/score_roles.py reference --spec "$role_spec" --output "$reference" "$capture_a" "$capture_b"
python3 scripts/score_roles.py score --spec "$role_spec" --reference "$reference" "$capture_a" "$capture_b"
```

I set `shortlist_only` for evidence with an unrecorded benchmark version, such as the earlier Artificial Analysis export. An exact score requires a reported matching effort. I use `route_scope: required` when serving route affects the benchmark evidence and `not_applicable` for route-independent evidence. A reference needs at least two eligible rows and variation in at least one metric. The report identifies its reference by hash and snapshot date and keeps coverage gaps visible even when the inputs yield zero composites. I keep specs, references, and reports local and use a new reference file when the benchmark version or scoring rules change.

### Evaluate the paired trial

Before running the tickets, I save a local `pilot.json` with the configuration IDs, harness, tool policy, starting commit and checks for each ticket, repeat count, retry budget, acceptance floor, and margins. Here is a small synthetic example showing the input format. I set the real tickets and thresholds before the pilot.

```json
{
  "role": "coder",
  "configurations": ["sol-high", "astra-xhigh"],
  "harness": "same coding harness",
  "tool_policy": "same tools and access",
  "tickets": [{"id": "ticket-a", "starting_commit": "example-revision", "acceptance_checks": ["Run the acceptance tests"]}],
  "runs_per_ticket": 1,
  "max_attempts": 2,
  "minimum_acceptance_rate": 0.8,
  "margins": {"acceptance_rate": 0.05, "cost_per_accepted": 0.1, "seconds_per_accepted": 30}
}
```

The attempt CSV has one row per attempt with `ticket,run,configuration,attempt,accepted,elapsed_seconds,cost_usd`. Run and attempt numbers start at 1. Each run ends at acceptance or the planned attempt limit. I record elapsed time in nonoverlapping intervals that include retry overhead and use `true` when the attempt meets the ticket’s acceptance checks. I add `public_order` to the plan when a comparable public composite ranks both configurations.

```sh
python3 scripts/score_pilot.py --plan "$pilot_plan" --attempts "$attempt_log"
```

The evaluator saves the input files and report under `results/collections/pilot/`. It checks paired coverage, reports first-pass and final acceptance, and includes failed runs and retries in the totals. Two matching inputs reuse the same report.

## Future improvements

### Reusable diversified role rankings

I’d add an opt-in role and diversification mode to `scripts/rank_models.py` so I can regenerate the private top-three tables for each snapshot.

- [ ] Add the four existing role profiles with their intelligence, speed, and cost weights. Score the full pool of eligible Artificial Analysis variants using the snapshot’s min-max bounds.
- [ ] After scoring, keep the highest-scoring variant per `model_developer` and show up to three distinct developers per role. Treat releases and effort settings from one developer as one family for this view.
- [ ] Write the role results to the private results directory with the source snapshot date, role weights, and family label.
- [ ] Verify that several top variants from the same developer yield one slot, and that rerunning the December 5 snapshot reproduces the saved diversified table.

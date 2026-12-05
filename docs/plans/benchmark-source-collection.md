# Benchmark source collection plan

December 5, 2026

I want repeatable snapshots from **Artificial Analysis, OpenRouter, and Vals AI** so I can compare quality, time, and cost without rebuilding the tables by hand. I’d automate OpenRouter first, use the official Artificial Analysis API when the right tier is available, and start Vals with a local import. A Firefox extension is an option for Vals if the source permits browser capture and the manual step is worth replacing.

| Source | First approach | What I can collect | Decision before building |
| --- | --- | --- | --- |
| Artificial Analysis | Official API plus local CSV import | Intelligence Index, estimated USD and time per Intelligence Index task on the full endpoint | Confirm Pro+ access and compare one capture with the existing current-reasoning snapshot. [API reference](https://artificialanalysis.ai/data-api/docs/reference) |
| OpenRouter | Automated public manifest and dated export | Benchmark accuracy, inference cost, and generation time. Search exports also carry reasoning effort. | Start with the aggregate benchmark export. Keep serving prices as their own snapshot series. [Export schema and license](https://openrouter.ai/api/v1/datasets/exports/README.md) |
| Vals AI | Manual or authorized export, then automated local import | Accuracy, cost per test, and duration per test for overall rows. The effort view shows accuracy and cost for a matched subset. | Confirm a supported leaderboard export or permission for a click-to-capture extension before automating collection. [Vals Index](https://www.vals.ai/benchmarks/vals_index) · [Vals export docs](https://docs.vals.ai/web_app/import_export) |

## Shared setup checklist

- [x] Start collector work on a clean branch from `origin/main` and carry over this plan. Keep `local-results` and its tracked `data/` snapshots local and out of shared branch history.
- [x] Carry over the `/results/` ignore rule and verify that an output path under `results/collections/` is ignored.

Work through OpenRouter, Artificial Analysis, and Vals AI in that order. Use the [shared finish checklist](#shared-finish-checklist) after the source checks.

## 1. OpenRouter · automate dated exports first

The public `benchmark-leaderboard` export covers GPQA Diamond and τ²-Bench Airline. Rows aggregate eligible nonzero-score runs over a rolling 90-day window. `avg_duration_per_task_ms` measures generation time. The separate `benchmark-runs` export also carries whole-run wall time. The dataset docs define each field, show how to cite the source under CC BY 4.0, and explain the cache behavior of the `latest` aliases. [OpenRouter export schema and license](https://openrouter.ai/api/v1/datasets/exports/README.md)

### OpenRouter checklist

- [x] Inspect the latest manifest and identify the dated export and validation fields.
- [x] Build the collector and save a manifest and its verified CSV together in the private archive.
- [x] Normalize the rows with run metadata and generation time for each benchmark.
- [x] Run the fixtures for unit conversion, single-run metadata, repeat runs, and invalid exports.
- [x] Import one live manifest and match cost and generation time for three source rows.

After the first verified import

- [x] Import `search-benchmark-lanes` and verify the research-helper view against the export.

### OpenRouter implementation details

1. Add `scripts/snapshot_openrouter_benchmarks.py`. Read the public [latest manifest](https://openrouter.ai/api/v1/datasets/exports/benchmark-leaderboard/latest.manifest.json), then fetch the dated CSV named in it. Save the manifest and CSV together. Verify the SHA-256, byte count, and CSV row count before accepting the snapshot. Use the manifest date for the file. Record the benchmark’s last run date and `benchmark_provenance.methodology_version`, the hash of the methodology text, in the normalized output. Mark the CSV as unchanged in capture metadata when its checksum matches the previous capture.
2. Normalize each row using the benchmark, immutable model ID, and provider. Preserve `accuracy`, `total_questions`, `run_count`, `accuracy_std_dev`, `last_run_timestamp`, `avg_cost_per_task_usd`, and `avg_duration_per_task_ms`. Carry the run count and last-run timestamp through to the ranking view so I can see sparse or stale results. Keep unavailable accuracy variation blank. Set the duration basis to `model_generation`. Keep reasoning effort blank where the export omits it. Produce one view per benchmark so science questions and airline tasks retain their own rankings.
3. Add `search-benchmark-lanes` after the first import works. Use its effort, search engine, surface, turn budget, score, cost, and generation latency for a research-helper view. Treat the routing board as a separate exploratory comparison until its rows are available through a supported export. Keep `scripts/snapshot_openrouter.py` for provider token prices. [Search export schema](https://openrouter.ai/api/v1/datasets/exports/README.md) · [Routing benchmarks](https://openrouter.ai/benchmarks/routers)

**Done when** a local fixture and one live manifest import both succeed, a rerun of the same manifest leaves the saved snapshot intact, and a bad checksum or missing column leaves the previous complete snapshot available. Check that `2500` ms produces `2.5` seconds of generation time and that a single-run row keeps its count, last-run timestamp, and blank accuracy variation. Verify the cost and generation time on three rows against their source leaderboard. [GPQA Diamond](https://openrouter.ai/benchmarks/gpqa-diamond/) · [τ²-Bench Airline](https://openrouter.ai/benchmarks/tau2-bench-airline/)

## 2. Artificial Analysis · automate with the official API

The Pro+ `GET /api/v2/language/models` endpoint includes `performance_v3.time_per_task_seconds` where measurements exist. The free endpoint provides Intelligence Index and total cost per task but omits time per task. Artificial Analysis estimates task time from benchmark token counts and measured output speed. Its website terms restrict automated page collection, so the collection path is the official API or an authorized local export. [API reference](https://artificialanalysis.ai/data-api/docs/reference) · [Benchmark methodology](https://artificialanalysis.ai/methodology) · [Website terms](https://artificialanalysis.ai/terms-of-use)

### Artificial Analysis checklist

- [ ] Configure the local API key and check the tier, quota, and available metrics with one small request.
- [x] Build the collector and archive every API page of a complete capture.
- [x] Reuse the importer to preserve IDs, effort, Index version, and available metrics.
- [x] Run the identity, missing-metric, pagination, key, and quota fixtures. Reproduce the December 5 ranking from the saved snapshot.

Finish using the path available to me

- [ ] **Pro+.** Validate a full capture against three source effort variants and compare its scope with the existing reasoning-model snapshot.
- [ ] **Free tier.** Verify an intelligence-and-cost capture. Use timing only from a matching authorized export and confirm rows with missing timing stay out of the three-metric ranking.

### Artificial Analysis implementation details

1. Add `scripts/snapshot_artificial_analysis.py`. Use `x-api-key` from the local `AA_API_KEY` environment variable. Save each JSON page before normalizing it. Follow `pagination.has_more`, record page count and index version, and reject an incomplete capture or an index version change mid-run. Check the documented plan and quotas with a small request before running a full pull. [Data API setup](https://artificialanalysis.ai/data-api/docs) · [API reference](https://artificialanalysis.ai/data-api/docs/reference)
2. Reuse the parsing rules in `scripts/import_artificial_analysis.py`. Key API rows by `id` within the capture. Preserve the raw `name`, `slug`, and source page. When the name ends in a recognized effort label, keep that label in `effort` and set `effort_source` to `derived_from_name`. Leave both fields blank when the name is ambiguous. Map `evaluations.artificial_analysis_intelligence_index`, `artificial_analysis_intelligence_index_cost.cost_per_task.total_cost`, and `performance_v3.time_per_task_seconds`. Label the duration `estimated_benchmark_task`. Use explicit `--output` paths under `results/collections/` for the import and ranking. Compare API scope with the current reasoning-model snapshot before treating its results as the same series. Retain the required attribution and check reuse rights before any publication. [API reference](https://artificialanalysis.ai/data-api/docs/reference) · [Data API attribution and licensing](https://artificialanalysis.ai/data-api/docs#attribution-and-licensing)
3. For free-tier access, save a clearly labeled intelligence-and-cost capture. Fill the timing column only from an authorized export that matches the benchmark and Index version, exact model variant, provider or endpoint basis, and timing measurement window. Otherwise leave it blank and keep those rows out of the three-metric ranking. The existing importer and ranker can already handle this local-file workflow. [Free endpoint fields](https://artificialanalysis.ai/data-api/docs/reference)

**Done when** one full capture matches source values for three effort variants, the importer preserves benchmark version and effort, and the current December 5 snapshot still reproduces its existing ranking. A fixture with distinct IDs and the same slug must preserve both rows. Use fixtures for missing timing, incomplete pagination, a missing key, the free-tier shape, and quota responses. A failure leaves the last complete ranking available.

## 3. Vals AI · start hybrid

The Vals Index leaderboard shows accuracy, cost per test, and duration per test. Its effort chart compares selected settings on matched task subsets and shows accuracy and cost. Vals documents export tools for customer-run evaluations. The current confirmed input for the public Index is the leaderboard, so a bulk export or browser capture needs a supported path from Vals. [Vals Index](https://www.vals.ai/benchmarks/vals_index) · [Methodology](https://www.vals.ai/methodology) · [Customer export docs](https://docs.vals.ai/web_app/import_export)

### Vals AI checklist

- [x] Save a small manual CSV or authorized export with the source date, Index version, and selected view.
- [x] Build the local importer and add dataset IDs and timing labels for each view.
- [x] Run the parsing fixtures for displayed units, duration precision, and blank values.
- [x] Verify a dated import against the source accuracy, cost, and duration values.
- [x] Import the full Vals Index overall leaderboard and verify the saved capture.

Optional Firefox follow-up

- [ ] Confirm Vals permits browser capture and that manual collection has become a recurring bottleneck.
- [ ] Build the overall-table extension and verify preview, row count, Save As, and rejection of changed headers or an incomplete selection with a local fixture.
- [ ] Compare one approved live capture with manual transcription.

### Vals AI implementation details

1. Start with a local CSV of selected public rows, or use the official export if Vals provides one. Record the page URL, Index version, leaderboard update date, capture time, and selected view. Parse fields by their column headers. Keep `model`, `effort`, `accuracy_pct`, `cost_usd_per_test`, and `duration_seconds_per_test`. Preserve the raw duration and its display precision alongside parsed seconds. Preserve the raw `Tokens / Test` value when available. A dash or empty cost cell maps to a blank value.
2. Add `scripts/import_vals.py` to validate a local CSV or JSON export and produce dated observations. Use `agent_wall_clock` for agentic test rows where Vals defines timing that way. Use `reported_test_duration` for the overall Index duration. Give the overall table and matched-effort subset separate dataset IDs. Keep effort-row duration blank unless Vals publishes it for the same run. [Vals timing definition](https://www.vals.ai/methodology) · [Effort methodology](https://www.vals.ai/blogs/reasoning-effort)
3. Build a Firefox extension only if Vals permits this capture and the manual step becomes a recurring bottleneck. Start with the overall HTML leaderboard. Use a toolbar click with `activeTab` and `scripting` on the approved URL. Read the displayed table, show a preview and row count, then use Firefox’s `downloads` permission and `saveAs` so I can choose the private import folder for the CSV or JSON. Keep the effort chart on manual import until an approved export of its displayed values is available. A changed header, mismatched view, or incomplete selection should stop the export and leave manual import available. [Mozilla activeTab](https://developer.mozilla.org/en-US/docs/Mozilla/Add-ons/WebExtensions/activeTab_permission) · [Mozilla scripting API](https://developer.mozilla.org/en-US/docs/Mozilla/Add-ons/WebExtensions/API/scripting) · [Mozilla file downloads](https://developer.mozilla.org/en-US/docs/Mozilla/Add-ons/WebExtensions/Working_with_files)

**Done when** a small authorized sample reproduces the visible accuracy, price, and duration values at their display precision, missing effort duration stays blank, and the import identifies the overall or effort view. Fixtures cover `41m47s` as `2507` seconds, `7m27s` as `447` seconds, `1h26m` as `5160` seconds at minute precision, `31.31m` preserved as raw tokens, and a dash as blank cost. If building the extension, test preview and Save As with a local fixture, then check one approved live capture against manual transcription.

## Shared storage and ranking

- **Archive.** Default all new collection and ranking entry points to `results/collections/<source>/<dataset>/<capture-id>/`. Check each resolved output before writing. It must stay under the repository’s `results/collections/` and `git check-ignore -q -- <path>` must succeed for the file. Verify that collection rejects a tracked file, an output under `data/`, and a symlink that escapes the archive. Keep scratch under `.agents/`. Each capture records source URL, capture time, source snapshot date, benchmark run date where known, and raw-file checksum.
- **Identity.** Keep exact model and provider IDs, effort, benchmark/version, harness or view where known, and sample count where available. Match rows by those settings for comparisons. Preserve the source’s units and timing definition alongside normalized seconds and USD per task.
- **Ranking.** Reuse the min-max math from `scripts/rank_models.py` within each benchmark and duration basis. The existing ranker labels its quality field as Intelligence Index, so add a source-aware adapter before ranking Vals accuracy or OpenRouter accuracy. Missing metrics stay blank and genuine zero cost remains valid.
- **Refresh.** Run locally on demand first. After repeat runs are stable, run the public OpenRouter export on a schedule and use the same pattern for Artificial Analysis if API access is available. Refresh Vals when its board changes. A failed source should report the reason and keep its previous complete snapshot visible.
- **Report.** Produce a private summary with the capture date, benchmark version, coverage, and ranked rows per source. Use the existing `results/LATEST-RESULT.md` as the review surface. Update it after reviewing a complete run so the current findings and trial role profiles stay available.

## Shared finish checklist

- [x] Verify that every collector rejects tracked output files, outputs under `data/`, and symlinks that escape the archive.
- [x] Build source-specific ranking and comparison views once all three adapters produce validated observations.
- [x] Review one complete capture from each source and update `results/LATEST-RESULT.md` with the private findings.
- [x] Run each available collection path again and verify that a failed refresh leaves its last complete snapshot available.
- [x] Set up scheduled OpenRouter refreshes once repeat runs are stable. Use the same pattern for Artificial Analysis if API access is available and refresh Vals when its board changes.

### December 5, 2026 checkpoint

I verified the saved Artificial Analysis reasoning snapshot, reran the dated OpenRouter leaderboard capture, and imported the full Vals Index overall leaderboard from a manually prepared CSV. The archived files passed checksum verification. The daily OpenRouter job is active.

For the next live Artificial Analysis capture, I need a local API key. I can use the saved export in the meantime. I’ll refresh Vals from a new local CSV when its leaderboard changes.

Before sharing code or docs

- [x] Verify that outgoing commit history contains zero changes under `data/`, `results/`, or `.agents/`.

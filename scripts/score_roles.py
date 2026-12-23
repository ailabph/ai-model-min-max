#!/usr/bin/env python3
"""Score model configurations for an agent role from public benchmark observations.

Three steps, all driven by one JSON spec (see SPEC FORMAT below):

  shortlist  One representative observed row per model release and benchmark.
             Evidence only: effort is shown as exact, mixed, or unknown; no composite.
  reference  Freeze per-benchmark min-max bounds from complete rows that clear the
             quality floor, plus full-group bounds for sensitivity. Refuses to overwrite.
  score      Score the spec's exact candidates (release + effort + route) against a
             frozen reference. Only candidates with every required benchmark complete
             and above the floor get a composite.

Inputs are capture directories or observations.csv files. Outputs go under
results/collections/ (default results/collections/roles/<role>/) and never into
a tracked file, outside the archive, or inside a completed capture.

SPEC FORMAT
  {
    "role": "coder",
    "aliases": {"<source>:<model_id>": "<canonical release>", ...},
    "metric_weights": {"quality": 0.5, "time": 0.2, "cost": 0.3},
    "normalizer": {"cost": {"kind": "linear"}, "time": {"kind": "log1p", "scale": 60}},
    "clip_threshold": 0.2,
    "benchmarks": [{
      "name": "or-gpqa", "weight": 1, "quality_floor": 0.6, "route_scope": "required",
      "source": "openrouter", "dataset": "benchmark-leaderboard", "view": "gpqa_diamond",
      "benchmark": "gpqa_diamond", "benchmark_version": "<exact>", "harness": "",
      "quality_metric": "accuracy", "quality_scale": "0-1",
      "cost_basis": "avg_inference_cost_per_task", "duration_basis": "model_generation"}],
    "candidates": [{"id": "sol-high", "model": "<canonical release>", "effort": "high", "route": "OpenAI"}]
  }

  route_scope is required on every scored benchmark: "required" (match the candidate's
  route against the row's serving route) or "not_applicable" (the benchmark's evidence
  is route-independent, stated explicitly). Effort is always matched exactly: every
  candidate needs a nonblank effort and only rows with that observed effort count.
  "shortlist_only": true keeps a benchmark in the shortlist but out of reference and
  score; benchmarks with a blank benchmark_version (e.g. an Artificial Analysis
  local-export) must be shortlist_only.

Rows only join a release through an explicit alias. A serving route is evidence
only where the source records one (OpenRouter benchmark-leaderboard `provider`);
an Artificial Analysis `provider` is the model developer, and Vals rows carry none.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from collection_common import (
    Archive, CAPTURE_MARKER, CollectionError, ROOT, read_observations,
)
from rank_collection import observations_path

GROUP_KEYS = ("source", "dataset", "view", "benchmark", "benchmark_version", "harness",
              "quality_metric", "quality_scale", "cost_basis", "duration_basis")
METRIC_COLUMNS = {"quality": "quality_value", "cost": "cost_usd_per_task", "time": "duration_seconds_per_task"}
HIGHER_IS_BETTER = {"quality": True, "cost": False, "time": False}
# Sources and datasets whose `provider` column names the serving route.
ROUTE_EVIDENCE = {("openrouter", "benchmark-leaderboard")}
ROUTE_SCOPES = {"required", "not_applicable"}


# ---------------------------------------------------------------- spec


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise CollectionError(f"Spec repeats keys: {', '.join(duplicates)}")
    return dict(pairs)


def positive(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise CollectionError(f"{where} must be a positive number, got {value!r}")
    return float(value)


def load_spec(path: Path) -> dict:
    raw = path.read_bytes()
    spec = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    spec["_sha256"] = hashlib.sha256(raw).hexdigest()
    if not isinstance(spec.get("role"), str) or not spec["role"].strip() or "/" in spec["role"]:
        raise CollectionError("Spec needs a role name without '/'")

    aliases = spec.setdefault("aliases", {})
    if not isinstance(aliases, dict) or not all(isinstance(k, str) and ":" in k and isinstance(v, str) and v
                                                for k, v in aliases.items()):
        raise CollectionError('aliases must map "<source>:<model_id>" to one canonical release name')

    weights = spec.get("metric_weights")
    if not isinstance(weights, dict) or set(weights) != set(METRIC_COLUMNS):
        raise CollectionError("metric_weights needs exactly quality, cost, and time")
    for metric, weight in weights.items():
        positive(weight, f"metric_weights.{metric}")

    normalizer = spec.setdefault("normalizer", {})
    for metric in ("cost", "time"):
        setting = normalizer.setdefault(metric, {"kind": "linear"})
        if setting.get("kind") == "log1p":
            positive(setting.get("scale"), f"normalizer.{metric}.scale")
        elif setting != {"kind": "linear"}:
            raise CollectionError(f"normalizer.{metric} must be linear or log1p with a positive scale")
    if set(normalizer) - {"cost", "time"}:
        raise CollectionError("normalizer covers cost and time only; quality is always linear")

    threshold = spec.get("clip_threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise CollectionError("clip_threshold must be a share between 0 and 1")

    benchmarks = spec.get("benchmarks")
    if not isinstance(benchmarks, list) or not benchmarks:
        raise CollectionError("Spec needs at least one benchmark")
    names, groups, scored_benchmark_ids = set(), set(), set()
    for index, bench in enumerate(benchmarks):
        where = f"benchmarks[{index}]"
        missing = {"name", "weight", "quality_floor", *GROUP_KEYS} - set(bench)
        if missing:
            raise CollectionError(f"{where} is missing {', '.join(sorted(missing))}")
        if not all(isinstance(bench[key], str) for key in GROUP_KEYS):
            raise CollectionError(f"{where}: benchmark identifiers must be text (use \"\" for no harness)")
        positive(bench["weight"], f"{where}.weight")
        floor = bench["quality_floor"]
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or floor < 0:
            raise CollectionError(f"{where}.quality_floor must be a non-negative number in native units")
        if "requires" in bench:
            raise CollectionError(f"{where}: 'requires' was replaced by route_scope; effort is always required")
        bench.setdefault("shortlist_only", False)
        if not isinstance(bench["shortlist_only"], bool):
            raise CollectionError(f"{where}.shortlist_only must be true or false")
        if not bench["shortlist_only"]:
            if bench.get("route_scope") not in ROUTE_SCOPES:
                raise CollectionError(f"{where}.route_scope must be stated: required or not_applicable")
            if not bench["benchmark_version"]:
                raise CollectionError(f"{where}: unversioned evidence can only be used with shortlist_only: true")
            if (bench["source"], bench["dataset"]) in ROUTE_EVIDENCE and bench["route_scope"] != "required":
                raise CollectionError(f"{where}: {bench['source']}/{bench['dataset']} rows record a serving route; "
                                      "route_scope must be required (or mark the benchmark shortlist_only)")
        group = tuple(bench[key] for key in GROUP_KEYS)
        if bench["name"] in names or group in groups:
            raise CollectionError(f"{where}: benchmark {bench['name']!r} is defined twice; give each one weight")
        names.add(bench["name"])
        groups.add(group)
        if not bench["shortlist_only"]:
            benchmark_id = (bench["source"], bench["benchmark"])
            if benchmark_id in scored_benchmark_ids:
                raise CollectionError(f"{where}: {benchmark_id[0]} benchmark {benchmark_id[1]!r} is already scored "
                                      "under another dataset, view, harness, or version; give it one weight")
            scored_benchmark_ids.add(benchmark_id)

    candidates = spec.setdefault("candidates", [])
    ids, configs = set(), set()
    for index, cand in enumerate(candidates):
        where = f"candidates[{index}]"
        if not isinstance(cand.get("id"), str) or not isinstance(cand.get("model"), str) or not cand["model"]:
            raise CollectionError(f"{where} needs text id and model (a canonical release)")
        if not isinstance(cand.get("effort"), str) or not cand["effort"].strip():
            raise CollectionError(f"{where} needs an exact effort; model-level rows never make an effort-level score")
        config = (cand["model"], cand.get("effort", ""), cand.get("route", ""))
        if cand["id"] in ids or config in configs:
            raise CollectionError(f"{where}: candidate {cand['id']!r} repeats an id or configuration")
        ids.add(cand["id"])
        configs.add(config)
    return spec


def benchmark_settings(spec: dict, bench: dict) -> dict:
    """Everything that must match between a frozen reference and a later scoring run."""
    return {
        "group": {key: bench[key] for key in GROUP_KEYS},
        "quality_floor": bench["quality_floor"], "weight": bench["weight"], "route_scope": bench["route_scope"],
        "metric_weights": spec["metric_weights"], "normalizer": spec["normalizer"],
        "clip_threshold": spec["clip_threshold"],
    }


# ---------------------------------------------------------------- rows


def read_rows(inputs: list[Path]) -> list[dict[str, str]]:
    rows = []
    for path in inputs:
        rows.extend(read_observations(observations_path(path)))
    return rows


def select_group(rows: list[dict[str, str]], bench: dict) -> list[dict[str, str]]:
    """Rows of exactly one capture for this benchmark definition."""
    matched = [row for row in rows if all(row[key] == bench[key] for key in GROUP_KEYS)]
    if not matched:
        versions = sorted({row["benchmark_version"] for row in rows
                           if row["source"] == bench["source"] and row["benchmark"] == bench["benchmark"]})
        raise CollectionError(f"No rows for benchmark {bench['name']!r} with its exact identifiers"
                              + (f"; inputs carry versions {versions}. Start a new reference." if versions else ""))
    captures = sorted({row["capture_id"] for row in matched})
    if len(captures) != 1:
        raise CollectionError(f"Benchmark {bench['name']!r} matches several captures {captures}; give one per group")
    seen = set()
    for row in matched:
        identity = (row["model_id"], row["provider"], row["effort"])
        if identity in seen:
            raise CollectionError(f"Benchmark {bench['name']!r} has duplicate row {identity}")
        seen.add(identity)
    return matched


def release_of(row: dict[str, str], aliases: dict[str, str]) -> tuple[str, str]:
    native = f"{row['source']}:{row['model_id']}"
    return (aliases[native], "alias") if native in aliases else (native, "unmapped")


def route_of(row: dict[str, str]) -> str:
    """The serving route when the source records one, else blank (unknown)."""
    return row["provider"] if (row["source"], row["dataset"]) in ROUTE_EVIDENCE else ""


def metric_values(row: dict[str, str]) -> dict[str, float | None]:
    return {metric: float(row[column]) if row[column] != "" else None for metric, column in METRIC_COLUMNS.items()}


def is_complete(row: dict[str, str]) -> bool:
    return None not in metric_values(row).values()


def passes_floor(row: dict[str, str], bench: dict) -> bool:
    quality = metric_values(row)["quality"]
    return quality is not None and quality >= bench["quality_floor"]


# ---------------------------------------------------------------- normalization


def transform(value: float, metric: str, normalizer: dict) -> float:
    setting = normalizer.get(metric, {"kind": "linear"})
    return math.log1p(value / setting["scale"]) if setting["kind"] == "log1p" else value


def bounds(rows: list[dict[str, str]]) -> dict[str, list[float]] | None:
    if not rows:
        return None
    values = [metric_values(row) for row in rows]
    return {metric: [min(v[metric] for v in values), max(v[metric] for v in values)] for metric in METRIC_COLUMNS}


def normalize(value: float, metric: str, limits: list[float], normalizer: dict) -> tuple[float, bool]:
    """Score 0..1 (1 is best), clipped to the reference, plus whether it clipped."""
    low, high = (transform(limit, metric, normalizer) for limit in limits)
    point = transform(value, metric, normalizer)
    if high == low:
        return 0.5, point != low
    share = (point - low) / (high - low)
    clipped = share < 0 or share > 1
    share = min(max(share, 0.0), 1.0)
    return (share if HIGHER_IS_BETTER[metric] else 1 - share), clipped


def benchmark_score(values: dict[str, float], limits: dict, spec: dict) -> tuple[float, dict, int]:
    scores, clips = {}, 0
    for metric, value in values.items():
        scores[metric], clipped = normalize(value, metric, limits[metric], spec["normalizer"])
        clips += clipped
    weights = spec["metric_weights"]
    total = sum(weights[m] * scores[m] for m in scores) / sum(weights.values())
    return total, scores, clips


# ---------------------------------------------------------------- shortlist


def representative(rows: list[dict[str, str]]) -> dict[str, str]:
    """Rule fixed before looking at metric values: complete coverage, then larger sample,
    more runs, newer last run, then provider, effort, and model id for a stable tie-break."""
    def number(row, column):
        return float(row[column]) if row[column] else -1.0
    ordered = sorted(rows, key=lambda r: (r["provider"], r["effort"], r["model_id"]))
    ordered.sort(key=lambda r: r["last_run_at"], reverse=True)
    ordered.sort(key=lambda r: (is_complete(r), number(r, "sample_count"), number(r, "run_count")), reverse=True)
    return ordered[0]


def shortlist(spec: dict, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for bench in spec["benchmarks"]:
        by_release: dict[str, list] = {}
        for row in select_group(rows, bench):
            release, status = release_of(row, spec["aliases"])
            by_release.setdefault(release, []).append((status, row))
        for release, members in sorted(by_release.items()):
            efforts = {row["effort"] for _, row in members}
            effort_label = efforts.pop() if len(efforts) == 1 and "" not in efforts else (
                "unknown" if efforts == {""} else "mixed")
            row = representative([row for _, row in members])
            status = members[0][0]
            out.append({
                "role": spec["role"], "benchmark_name": bench["name"], "release": release, "alias_status": status,
                "rows_for_release": str(len(members)), "selected_model_id": row["model_id"],
                "selected_effort": row["effort"] or "unknown", "release_effort": effort_label,
                "route": route_of(row) or "unknown", "provider_field": row["provider"],
                "quality": row["quality_value"], "cost_usd_per_task": row["cost_usd_per_task"],
                "duration_seconds_per_task": row["duration_seconds_per_task"],
                "complete": "yes" if is_complete(row) else "no",
                "passes_floor": "yes" if passes_floor(row, bench) else "no",
                "source": row["source"], "dataset": row["dataset"], "capture_id": row["capture_id"],
                "snapshot_date": row["snapshot_date"], "captured_at": row["captured_at"],
                "benchmark_version": row["benchmark_version"], "quality_scale": row["quality_scale"],
                "cost_basis": row["cost_basis"], "duration_basis": row["duration_basis"],
                "sample_count": row["sample_count"], "run_count": row["run_count"],
            })
    return out


# ---------------------------------------------------------------- reference


def scored_benchmarks(spec: dict) -> list[dict]:
    scored = [bench for bench in spec["benchmarks"] if not bench["shortlist_only"]]
    if not scored:
        raise CollectionError("Every benchmark is shortlist_only; nothing to reference or score")
    return scored


def build_reference(spec: dict, rows: list[dict[str, str]]) -> dict:
    benchmarks = {}
    for bench in scored_benchmarks(spec):
        group = select_group(rows, bench)
        complete = [row for row in group if is_complete(row)]
        eligible = [row for row in complete if passes_floor(row, bench)]
        if len(eligible) < 2:
            raise CollectionError(f"Benchmark {bench['name']!r}: {len(eligible)} complete row(s) clear quality floor "
                                  f"{bench['quality_floor']}; a reference needs at least 2 to compare")
        limits = bounds(eligible)
        flat = sorted(metric for metric, (low, high) in limits.items() if low == high)
        if len(flat) == len(METRIC_COLUMNS):
            raise CollectionError(f"Benchmark {bench['name']!r}: every metric is identical across the reference rows; "
                                  "no comparative information")
        benchmarks[bench["name"]] = {
            **benchmark_settings(spec, bench),
            "capture_id": group[0]["capture_id"], "snapshot_date": group[0]["snapshot_date"],
            "captured_at": group[0]["captured_at"],
            "bounds": limits, "flat_metrics": flat, "full_group_bounds": bounds(complete),
            "rows": {"group": len(group), "complete": len(complete), "floor_eligible": len(eligible)},
        }
    return {"role": spec["role"], "spec_sha256": spec["_sha256"], "benchmarks": benchmarks}


# ---------------------------------------------------------------- scoring


def candidate_row(cand: dict, bench: dict, group: list[dict[str, str]], aliases: dict) -> tuple[dict | None, str]:
    """The single exact row for a candidate, or None with the reason."""
    rows = [row for row in group if release_of(row, aliases)[0] == cand["model"]]
    if not rows:
        return None, "no_release_rows"
    known = [row for row in rows if row["effort"]]
    if not known:
        return None, "effort_unknown"
    rows = [row for row in known if row["effort"].casefold() == cand["effort"].casefold()]
    if not rows:
        return None, "effort_mismatch"
    if bench["route_scope"] == "required":
        if not cand.get("route"):
            return None, "candidate_route_unset"
        if (bench["source"], bench["dataset"]) not in ROUTE_EVIDENCE:
            return None, "route_unknown"
        rows = [row for row in rows if route_of(row) == cand["route"]]
        if not rows:
            return None, "route_mismatch"
    if len(rows) > 1:
        return None, "ambiguous_rows"
    row = rows[0]
    if not is_complete(row):
        return row, "metric_gap"
    if not passes_floor(row, bench):
        return row, "below_floor"
    return row, "ok"


def reference_digest(reference: dict) -> str:
    """SHA-256 of a reference as written by this tool (sorted, indented JSON plus newline)."""
    return hashlib.sha256((json.dumps(reference, indent=2, sort_keys=True) + "\n").encode()).hexdigest()


def score(spec: dict, reference: dict, rows: list[dict[str, str]], reference_sha256: str = "") -> dict:
    """``reference_sha256`` is the reference file's content hash; it defaults to the canonical form."""
    scored = scored_benchmarks(spec)
    if reference.get("role") != spec["role"] or set(reference["benchmarks"]) != {b["name"] for b in scored}:
        raise CollectionError("Reference role or benchmarks differ from the spec; freeze a new reference")
    for bench in scored:
        frozen = reference["benchmarks"][bench["name"]]
        current = benchmark_settings(spec, bench)
        if any(frozen[key] != value for key, value in current.items()):
            raise CollectionError(f"Benchmark {bench['name']!r} settings or version differ from the reference; "
                                  "start a new reference instead of comparing unlike scores")

    results, clip_report, provenance = [], {}, {}
    for bench in scored:
        group = select_group(rows, bench)
        frozen = reference["benchmarks"][bench["name"]]
        provenance[bench["name"]] = {
            "reference_capture_id": frozen["capture_id"], "reference_snapshot_date": frozen["snapshot_date"],
            "scored_capture_id": group[0]["capture_id"], "scored_snapshot_date": group[0]["snapshot_date"],
            "flat_metrics": frozen.get("flat_metrics", []),
        }
        clipped_values = scored_values = 0
        for cand in spec["candidates"]:
            row, status = candidate_row(cand, bench, group, spec["aliases"])
            entry = {"candidate": cand["id"], "benchmark": bench["name"], "status": status,
                     "capture_id": group[0]["capture_id"], "row": None}
            if row is not None:
                entry["row"] = {key: row[key] for key in ("model_id", "provider", "effort", "quality_value",
                                                          "cost_usd_per_task", "duration_seconds_per_task")}
            if status == "ok":
                values = metric_values(row)
                outside = [m for m in frozen.get("flat_metrics", []) if values[m] != frozen["bounds"][m][0]]
                if outside:
                    # A collapsed reference has no scale to place a different value on.
                    status = entry["status"] = "outside_flat_reference"
                    entry["outside_flat_metrics"] = outside
            if status == "ok":
                total, parts, clips = benchmark_score(values, frozen["bounds"], spec)
                alt_total, _, _ = benchmark_score(values, frozen["full_group_bounds"], spec)
                entry.update(score=total, metric_scores=parts, clipped_metrics=clips, full_group_score=alt_total)
                clipped_values += clips
                scored_values += len(parts)
            results.append(entry)
        share = clipped_values / scored_values if scored_values else 0.0
        clip_report[bench["name"]] = {"clipped_share": share,
                                      "over_threshold": share > spec["clip_threshold"]}

    weights = {b["name"]: b["weight"] for b in scored}
    composites = []
    for cand in spec["candidates"]:
        entries = [e for e in results if e["candidate"] == cand["id"]]
        gaps = {e["benchmark"]: e["status"] for e in entries if e["status"] != "ok"}
        item = {"candidate": cand["id"], "model": cand["model"], "effort": cand.get("effort", ""),
                "route": cand.get("route", ""), "gaps": gaps, "composite": None, "full_group_composite": None}
        if not gaps:
            item["composite"] = sum(weights[e["benchmark"]] * e["score"] for e in entries) / sum(weights.values())
            item["full_group_composite"] = (sum(weights[e["benchmark"]] * e["full_group_score"] for e in entries)
                                            / sum(weights.values()))
        composites.append(item)

    ranked = [c for c in composites if c["composite"] is not None]
    order = [c["candidate"] for c in sorted(ranked, key=lambda c: (-c["composite"], c["candidate"]))]
    alt_order = [c["candidate"] for c in sorted(ranked, key=lambda c: (-c["full_group_composite"], c["candidate"]))]
    for c in ranked:
        c["rank"], c["full_group_rank"] = order.index(c["candidate"]) + 1, alt_order.index(c["candidate"]) + 1
    return {"role": spec["role"], "reference_spec_sha256": reference["spec_sha256"],
            "reference_sha256": reference_sha256 or reference_digest(reference),
            "spec_sha256": spec["_sha256"], "benchmarks": provenance,
            "rank_changes_under_full_group_bounds": order != alt_order,
            "order": order, "full_group_order": alt_order, "clipping": clip_report,
            "candidates": composites, "evidence": results}


# ---------------------------------------------------------------- output


def write_guarded(archive: Archive, path: Path, text: str, *, overwrite: bool = True) -> Path:
    target = archive.check_target(path)
    for folder in (target, *target.parents):
        if (folder / CAPTURE_MARKER).is_file():
            raise CollectionError(f"Refusing to write inside completed capture {folder}")
        if folder == archive.root:
            break
    if not overwrite and target.exists():
        raise CollectionError(f"{target} exists; references are frozen. Choose a new --output.")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".score-", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as file:
            file.write(text)
        if overwrite:
            os.replace(temp, target)
        else:
            os.link(temp, target)  # fails rather than replace a reference that appeared meanwhile
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return target


def to_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=ROOT, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("shortlist", "Evidence shortlist CSV (default roles/<role>/shortlist.csv)."),
                       ("reference", "Freeze bounds JSON (default roles/<role>/reference-<spec sha12>.json)."),
                       ("score", "Score candidates JSON (default roles/<role>/"
                                 "score-<spec sha12>-ref<reference sha12>-cap<scored captures hash8>.json).")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--spec", type=Path, required=True)
        command.add_argument("inputs", nargs="+", type=Path, help="Capture dirs or observations.csv files.")
        command.add_argument("--output", type=Path, help="Path under results/collections/, or - for stdout.")
        if name == "score":
            command.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    archive = Archive(args.repo)

    try:
        spec = load_spec(args.spec)
        rows = read_rows(args.inputs)
        folder = archive.root / "roles" / spec["role"]
        tag = spec["_sha256"][:12]
        if args.command == "shortlist":
            result = shortlist(spec, rows)
            text, default = to_csv(result), folder / "shortlist.csv"
            summary = f"{len(result)} release rows; {sum(r['complete'] == 'yes' for r in result)} complete"
        elif args.command == "reference":
            result = build_reference(spec, rows)
            text, default = json.dumps(result, indent=2, sort_keys=True) + "\n", folder / f"reference-{tag}.json"
            summary = ", ".join(f"{name}: {b['rows']['floor_eligible']}/{b['rows']['group']} rows set bounds"
                                for name, b in result["benchmarks"].items())
        else:
            raw_reference = args.reference.read_bytes()
            reference = json.loads(raw_reference)
            result = score(spec, reference, rows, hashlib.sha256(raw_reference).hexdigest())
            captures = sorted(f"{b['scored_capture_id']}" for b in result["benchmarks"].values())
            capture_tag = hashlib.sha256("\n".join(captures).encode()).hexdigest()[:8]
            text = json.dumps(result, indent=2, sort_keys=True) + "\n"
            default = folder / f"score-{tag}-ref{result['reference_sha256'][:12]}-cap{capture_tag}.json"
            lines = [f"  {c.get('rank', '-'):>2} {c['candidate']}: "
                     + (f"{c['composite']:.4f} (full-group rank {c['full_group_rank']})" if c["composite"] is not None
                        else f"incomplete {c['gaps']}") for c in result["candidates"]]
            flags = [name for name, clip in result["clipping"].items() if clip["over_threshold"]]
            summary = "\n".join([*lines, f"rank changes under full-group bounds: {result['rank_changes_under_full_group_bounds']}",
                                 f"clipping over threshold: {flags or 'none'}"])
        if args.output and str(args.output) == "-":
            sys.stdout.write(text)
            return
        written = write_guarded(archive, args.output or default, text, overwrite=args.command != "reference")
        print(f"{summary}\nWrote {written}.")
    except (CollectionError, OSError, csv.Error, json.JSONDecodeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())

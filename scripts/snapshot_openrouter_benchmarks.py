#!/usr/bin/env python3
"""Archive a verified OpenRouter benchmark export and normalize it into observations.

Reads the dataset manifest, downloads the dated CSV it names, and accepts it only
when the byte count, SHA-256, row count, and columns all match. The capture lands
in results/collections/openrouter/<dataset>/<snapshot-date>/. Provider token
prices stay in scripts/snapshot_openrouter.py.

Source: OpenRouter (openrouter.ai), licensed under CC BY 4.0.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys

from collection_common import (
    Archive, CollectionError, ROOT, StagedCapture, decimal_or_blank, http_get, ms_to_seconds,
    observation, read_capture, report_publish, sha256_bytes, utc_now,
)

SOURCE = "openrouter"
EXPORT_BASE = "https://openrouter.ai/api/v1/datasets/exports"
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DATASET_COLUMNS = {
    "benchmark-leaderboard": (
        "benchmark", "benchmark_page_url", "model_permaslug", "model_slug", "model_name",
        "provider_name", "accuracy", "accuracy_std_dev", "run_count", "total_questions",
        "avg_cost_per_task_usd", "avg_duration_per_task_ms", "last_run_timestamp",
    ),
    "search-benchmark-lanes": (
        "benchmark", "benchmark_page_url", "model_permaslug", "model_name", "search_engine",
        "surface", "max_agent_turns", "reasoning_effort", "score", "runs", "total_questions",
        "cost_per_task_usd", "latency_mean_ms", "last_run_at",
    ),
}


def validate_manifest(manifest: dict, dataset: str) -> dict:
    if not isinstance(manifest, dict) or manifest.get("dataset") != dataset:
        raise CollectionError(f"Manifest is not for dataset {dataset!r}")
    snapshot_date = manifest.get("snapshot_date")
    if not isinstance(snapshot_date, str) or not DATE.fullmatch(snapshot_date):
        raise CollectionError(f"Manifest snapshot_date is invalid: {snapshot_date!r}")
    csv_file = (manifest.get("files") or {}).get("csv") or {}
    url, size, digest = csv_file.get("url"), csv_file.get("bytes"), csv_file.get("sha256")
    expected_url = f"{EXPORT_BASE}/{dataset}/{snapshot_date}.csv"
    if url != expected_url:
        raise CollectionError(f"Manifest CSV URL {url!r} is not the dated export {expected_url}")
    if type(size) is not int or size <= 0:
        raise CollectionError("Manifest files.csv.bytes must be a positive integer")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise CollectionError("Manifest files.csv.sha256 must be a lowercase SHA-256 digest")
    if type(manifest.get("row_count")) is not int or manifest["row_count"] < 0:
        raise CollectionError("Manifest row_count must be a non-negative integer")
    return csv_file


def verify_csv(data: bytes, manifest: dict, dataset: str) -> list[dict[str, str]]:
    """Check the CSV bytes against the manifest before anything is archived."""
    csv_file = manifest["files"]["csv"]
    if len(data) != csv_file["bytes"]:
        raise CollectionError(f"CSV is {len(data)} bytes; manifest says {csv_file['bytes']}")
    digest = sha256_bytes(data)
    if digest != csv_file["sha256"]:
        raise CollectionError(f"CSV SHA-256 {digest} does not match manifest {csv_file['sha256']}")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    missing = set(DATASET_COLUMNS[dataset]) - set(reader.fieldnames or [])
    if missing:
        raise CollectionError(f"CSV is missing columns: {', '.join(sorted(missing))}")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise CollectionError("CSV row width differs from the header")
    if len(rows) != manifest["row_count"]:
        raise CollectionError(f"CSV has {len(rows)} rows; manifest says {manifest['row_count']}")
    return rows


def normalize(rows: list[dict[str, str]], manifest: dict, capture_id: str, captured_at: str) -> list[dict[str, str]]:
    dataset = manifest["dataset"]
    provenance = manifest.get("benchmark_provenance") or {}
    common = dict(
        source=SOURCE, dataset=dataset, capture_id=capture_id, snapshot_date=manifest["snapshot_date"],
        captured_at=captured_at, source_url=manifest["files"]["csv"]["url"],
        benchmark_version=provenance.get("methodology_version", ""),
    )
    observations = []
    for line, row in enumerate(rows, start=2):
        where = f"CSV line {line}"
        number = lambda column: decimal_or_blank(row[column], f"{where} {column}")
        if dataset == "benchmark-leaderboard":
            duration_ms = number("avg_duration_per_task_ms")
            observations.append(observation(
                **common, view=row["benchmark"], benchmark=row["benchmark"],
                model_id=row["model_permaslug"], model_slug=row["model_slug"], model_name=row["model_name"],
                provider=row["provider_name"],
                quality_metric="accuracy", quality_value=number("accuracy"), quality_scale="0-1",
                cost_usd_per_task=number("avg_cost_per_task_usd"), cost_basis="avg_inference_cost_per_task",
                duration_seconds_per_task=ms_to_seconds(duration_ms), duration_basis="model_generation",
                duration_raw=f"{duration_ms} ms" if duration_ms else "", duration_precision="ms",
                sample_count=number("total_questions"), run_count=number("run_count"),
                quality_std_dev=number("accuracy_std_dev"), last_run_at=row["last_run_timestamp"],
                source_row_ref=row["benchmark_page_url"],
            ))
        else:
            latency_ms = number("latency_mean_ms")
            turns = row["max_agent_turns"].strip() or "default"
            effort = row["reasoning_effort"].strip()
            observations.append(observation(
                **common, view=row["benchmark"], benchmark=row["benchmark"],
                harness=f"search={row['search_engine']};surface={row['surface']};turns={turns}",
                model_id=row["model_permaslug"], model_name=row["model_name"],
                effort=effort, effort_source="export" if effort else "",
                quality_metric="score", quality_value=number("score"), quality_scale="0-1",
                cost_usd_per_task=number("cost_per_task_usd"), cost_basis="inference_and_search_per_question",
                duration_seconds_per_task=ms_to_seconds(latency_ms), duration_basis="model_generation",
                duration_raw=f"{latency_ms} ms" if latency_ms else "", duration_precision="ms",
                sample_count=number("total_questions"), run_count=number("runs"),
                last_run_at=row["last_run_at"], source_row_ref=row["benchmark_page_url"],
            ))
    return observations


def collect(archive: Archive, dataset: str, manifest_bytes: bytes, fetch_csv, manifest_url: str) -> int:
    manifest = json.loads(manifest_bytes)
    csv_file = validate_manifest(manifest, dataset)
    capture_id = manifest["snapshot_date"]

    existing = archive.capture_dir(SOURCE, dataset, capture_id)
    if existing.exists():
        saved = read_capture(existing) if (existing / "capture.json").is_file() else {}
        if saved.get("csv_sha256") == csv_file["sha256"]:
            print(f"Unchanged: {existing} already holds this verified export. Nothing written.")
            return 0
        raise CollectionError(f"{existing} exists with different contents; dated exports are immutable. Kept it.")

    previous = archive.latest_capture(SOURCE, dataset, before=capture_id)  # earlier source snapshot only
    data = fetch_csv(csv_file["url"])
    rows = verify_csv(data, manifest, dataset)
    captured_at = utc_now()
    observations = normalize(rows, manifest, capture_id, captured_at)

    unchanged_from = ""
    if previous is not None and read_capture(previous).get("csv_sha256") == csv_file["sha256"]:
        unchanged_from = previous.name
    provenance = manifest.get("benchmark_provenance") or {}
    with StagedCapture(archive, SOURCE, dataset, capture_id) as stage:
        stage.write_bytes("manifest.json", manifest_bytes)
        stage.write_bytes(f"{capture_id}.csv", data)
        stage.write_observations(observations)
        final = stage.publish({
            "source": SOURCE, "dataset": dataset, "capture_id": capture_id,
            "captured_at": captured_at, "snapshot_date": capture_id,
            "retrieved_at": manifest.get("retrieved_at", ""),
            "manifest_url": manifest_url, "source_url": csv_file["url"],
            "csv_sha256": csv_file["sha256"], "csv_bytes": csv_file["bytes"], "row_count": len(rows),
            "methodology_version": provenance.get("methodology_version", ""),
            "last_run_by_benchmark": provenance.get("last_run_by_benchmark", {}),
            "unchanged_from": unchanged_from,
            "attribution": manifest.get("attribution", ""), "license": manifest.get("license", {}),
            "display_scope": "aggregate leaderboard rows as exported; one view per benchmark",
        })
    report_publish(final, len(observations), f" (unchanged from {unchanged_from})" if unchanged_from else "")
    return len(observations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASET_COLUMNS), default="benchmark-leaderboard")
    parser.add_argument("--date", help="Fetch the dated manifest for YYYY-MM-DD instead of latest.")
    parser.add_argument("--manifest-file", type=Path, help="Offline: read this saved manifest instead of fetching.")
    parser.add_argument("--csv-file", type=Path, help="Offline: read this saved CSV instead of fetching.")
    parser.add_argument("--repo", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        if bool(args.manifest_file) != bool(args.csv_file):
            raise CollectionError("--manifest-file and --csv-file go together")
        if args.date and not DATE.fullmatch(args.date):
            raise CollectionError("--date must be YYYY-MM-DD")
        manifest_url = f"{EXPORT_BASE}/{args.dataset}/{args.date or 'latest'}.manifest.json"
        if args.manifest_file:
            manifest_bytes = args.manifest_file.read_bytes()
            manifest_url = f"file:{args.manifest_file.name}"
            fetch_csv = lambda _url: args.csv_file.read_bytes()
        else:
            manifest_bytes, _ = http_get(manifest_url)
            fetch_csv = lambda url: http_get(url)[0]
        collect(Archive(args.repo), args.dataset, manifest_bytes, fetch_csv, manifest_url)
    except (CollectionError, OSError, csv.Error, json.JSONDecodeError, UnicodeDecodeError) as error:
        parser.exit(1, f"error: {error}\nPrevious complete captures were left in place.\n")


if __name__ == "__main__":
    sys.exit(main())

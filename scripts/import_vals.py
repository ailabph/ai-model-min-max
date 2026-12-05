#!/usr/bin/env python3
"""Import a local Vals AI leaderboard CSV or JSON (manual transcription or authorized export).

Columns are matched by header: Model, Effort, Accuracy, Cost / Test, Duration / Test,
Tokens / Test. Durations such as "41m47s" or "1h26m" become seconds and keep their
raw text and display precision. Tokens stay raw ("31.31m"). A dash or blank cost is blank.

The overall table and the matched-effort subset are separate datasets. Effort rows
keep duration blank unless --effort-duration-same-run says Vals published it for
the same run. No live collection happens here.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from decimal import Decimal
import io
import json
from pathlib import Path
import re
import sys

from collection_common import (
    Archive, CollectionError, MISSING_TEXT, ROOT, StagedCapture, decimal_or_blank, observation,
    report_publish, sha256_bytes,
)

SOURCE = "vals-ai"
HEADER_ALIASES = {
    "model": "model", "model_name": "model",
    "effort": "effort", "reasoning_effort": "effort",
    "accuracy": "accuracy", "accuracy_pct": "accuracy_pct", "accuracy_percent": "accuracy_pct",
    "cost_test": "cost", "cost_per_test": "cost", "cost_usd_per_test": "cost",
    "duration_test": "duration", "duration_per_test": "duration", "duration_seconds_per_test": "duration_seconds",
    "tokens_test": "tokens", "tokens_per_test": "tokens",
}
DURATION = re.compile(r"(?:(?P<h>\d+)h)?\s*(?:(?P<m>\d+)m)?\s*(?:(?P<s>\d+(?:\.\d+)?)s)?")
TIMING_BASIS = {"reported": "reported_test_duration", "agentic": "agent_wall_clock"}


def header_key(header: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", header.casefold().replace("$", "usd").replace("%", "pct")).strip("_")
    return HEADER_ALIASES.get(key, HEADER_ALIASES.get(key.removesuffix("_usd"), key))


def parse_duration(raw: str, where: str) -> tuple[str, str]:
    """Return (seconds, precision) for displays like 41m47s, 7m27s, 1h26m. Blank stays blank."""
    text = raw.strip().replace(" ", "")
    if text.casefold() in MISSING_TEXT:
        return "", ""
    match = DURATION.fullmatch(text)
    if not text or not match or not any(match.group(unit) for unit in "hms"):
        raise CollectionError(f"{where}: unrecognized duration {raw!r}")
    seconds = (Decimal(match["h"] or 0) * 3600 + Decimal(match["m"] or 0) * 60 + Decimal(match["s"] or 0))
    precision = "second" if match["s"] else "minute" if match["m"] else "hour"
    return format(seconds.normalize(), "f") if seconds else "0", precision


def parse_accuracy(raw: str, where: str, percent_header: bool) -> str:
    """Percent only. A generic Accuracy column must show "%" on every value; a bare
    number is accepted only under an explicit percent header such as accuracy_pct."""
    text = raw.strip()
    if text.casefold() not in MISSING_TEXT and not percent_header and not text.endswith("%"):
        raise CollectionError(f"{where}: accuracy {raw!r} has no %; label the unit or use an accuracy_pct column")
    value = decimal_or_blank(text.removesuffix("%").strip(), f"{where} accuracy")
    if value and Decimal(value) > 100:
        raise CollectionError(f"{where}: accuracy {raw!r} is above 100%")
    return value


def parse_cost(raw: str, where: str) -> str:
    return decimal_or_blank(raw.strip().removeprefix("$").strip(), f"{where} cost")


def read_rows(path: Path, data: bytes) -> list[dict[str, str]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(data)
        records = payload.get("rows") if isinstance(payload, dict) else payload
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            raise CollectionError("JSON input must be a list of row objects or {\"rows\": [...]}")
        rows = [{header_key(k): "" if v is None else str(v) for k, v in r.items()} for r in records]
    elif path.suffix.lower() == ".csv":
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig")), strict=True)
        headers = [header_key(h) for h in next(reader, [])]
        if len(headers) != len(set(headers)) or "" in headers:
            raise CollectionError("CSV header has duplicate or empty columns")
        rows = []
        for values in reader:
            if not values:
                continue
            if len(values) != len(headers):
                raise CollectionError(f"CSV line {reader.line_num}: row width differs from the header")
            rows.append(dict(zip(headers, values)))
    else:
        raise CollectionError("Expected a .csv or .json input")
    if not rows:
        raise CollectionError("Input has no rows")
    return rows


def build_observations(rows, args, capture_id: str, dataset: str) -> list[dict[str, str]]:
    observations, seen = [], set()
    for number, row in enumerate(rows, start=1):
        where = f"row {number}"
        if "duration" in row and "duration_seconds" in row:
            raise CollectionError(f"{where}: give Duration / Test or duration_seconds_per_test, not both")
        has_duration = {"duration", "duration_seconds"} & set(row)
        if "accuracy" in row and "accuracy_pct" in row:
            raise CollectionError(f"{where}: give Accuracy or accuracy_pct, not both")
        missing = {"model", "cost"} - set(row)
        if not {"accuracy", "accuracy_pct"} & set(row):
            missing.add("accuracy")
        if args.view == "overall" and not has_duration:
            missing.add("duration")
        if missing:
            raise CollectionError(f"{where}: missing columns for the {args.view} view: {', '.join(sorted(missing))}")
        model, effort = row["model"].strip(), row.get("effort", "").strip()
        if not model:
            raise CollectionError(f"{where}: model is empty")
        if (model, effort) in seen:
            raise CollectionError(f"{where}: duplicate model and effort {model!r} / {effort!r}")
        seen.add((model, effort))
        if "duration_seconds" in row:  # header says seconds: bare number, no display parsing
            raw_duration = row["duration_seconds"].strip()
            seconds = decimal_or_blank(raw_duration, f"{where} duration_seconds_per_test")
            precision = "as_given" if seconds else ""
        else:
            raw_duration = row.get("duration", "").strip()
            seconds, precision = parse_duration(raw_duration, where)
        if args.view == "effort" and seconds and not args.effort_duration_same_run:
            raise CollectionError(f"{where}: effort rows keep duration blank unless --effort-duration-same-run")
        observations.append(observation(
            source=SOURCE, dataset=dataset, view=args.view, capture_id=capture_id,
            snapshot_date=args.board_updated, captured_at=args.captured_at, source_url=args.source_url,
            benchmark=args.benchmark, benchmark_version=args.index_version,
            model_id=model, model_name=model, effort=effort, effort_source="displayed" if effort else "",
            quality_metric="accuracy", quality_value=parse_accuracy(row.get("accuracy", row.get("accuracy_pct", "")), where, "accuracy_pct" in row), quality_scale="0-100",
            cost_usd_per_task=parse_cost(row["cost"], where), cost_basis="cost_per_test",
            duration_seconds_per_task=seconds,
            duration_basis=TIMING_BASIS[args.timing] if args.view == "overall" or args.effort_duration_same_run else "",
            duration_raw=raw_duration, duration_precision=precision,
            tokens_raw=row.get("tokens", "").strip(), source_row_ref=f"{args.input.name}#{number}",
        ))
    return observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Local Vals CSV or JSON.")
    parser.add_argument("--view", choices=("overall", "effort"), required=True,
                        help="overall table or matched-effort subset; they become separate datasets.")
    parser.add_argument("--source-url", required=True, help="Page the rows came from.")
    parser.add_argument("--index-version", required=True, help="Vals Index version shown on the page.")
    parser.add_argument("--board-updated", required=True, help="Leaderboard update date, YYYY-MM-DD.")
    parser.add_argument("--captured-at", required=True, help="When the rows were captured, ISO 8601.")
    parser.add_argument("--capture-method", required=True, choices=("manual", "authorized-export"),
                        help="How the input was produced (recorded for audit).")
    parser.add_argument("--benchmark", default="vals_index", help="Benchmark id (default vals_index).")
    parser.add_argument("--timing", choices=sorted(TIMING_BASIS), default="reported",
                        help="reported = reported_test_duration; agentic = agent_wall_clock.")
    parser.add_argument("--effort-duration-same-run", action="store_true",
                        help="Effort view only: Vals published duration for the same run.")
    parser.add_argument("--note", default="", help="Free-text provenance note, e.g. sample or repeat import.")
    parser.add_argument("--repo", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        for value, name in ((args.board_updated, "--board-updated"), (args.captured_at, "--captured-at")):
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        data = args.input.read_bytes()
        digest = sha256_bytes(data)
        dataset = f"{args.benchmark.replace('_', '-')}-{args.view}"
        # Provenance that changes meaning is part of the identity, so corrected
        # metadata makes a new capture instead of returning the old one.
        provenance = [args.view, args.source_url, args.index_version, args.board_updated, args.captured_at,
                      args.capture_method, args.benchmark, args.timing, args.effort_duration_same_run]
        identity = sha256_bytes(data + json.dumps(provenance).encode())
        capture_id = f"{args.captured_at[:10]}-{identity[:12]}"
        archive = Archive(args.repo)
        if archive.capture_dir(SOURCE, dataset, capture_id).exists():
            print(f"Unchanged: {dataset}/{capture_id} already holds this input. Nothing written.")
            return
        rows = build_observations(read_rows(args.input, data), args, capture_id, dataset)
        with StagedCapture(archive, SOURCE, dataset, capture_id) as stage:
            stage.write_bytes(f"input{args.input.suffix.lower()}", data)
            stage.write_observations(rows)
            final = stage.publish({
                "source": SOURCE, "dataset": dataset, "view": args.view, "capture_id": capture_id,
                "captured_at": args.captured_at, "board_updated": args.board_updated,
                "source_url": args.source_url, "index_version": args.index_version,
                "capture_method": args.capture_method, "input_name": args.input.name, "input_sha256": digest,
                "timing_basis": rows[0]["duration_basis"], "note": args.note, "row_count": len(rows),
            })
        report_publish(final, len(rows))
    except (CollectionError, OSError, csv.Error, json.JSONDecodeError, ValueError) as error:
        parser.exit(1, f"error: {error}\nPrevious complete captures were left in place.\n")


if __name__ == "__main__":
    sys.exit(main())

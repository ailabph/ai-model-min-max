#!/usr/bin/env python3
"""Rank or compare normalized benchmark observations, one source-specific group at a time.

rank     Min-max rank (math from rank_models.py) within each group of
         source, dataset, capture, view, benchmark, benchmark version, harness,
         quality metric, cost basis, and duration basis. Unlike groups and
         different captures are never mixed.
         Quality is higher-better; cost and duration are lower-better.
         Rows missing a used metric are listed with a blank rank; zero is a valid value.
         Groups whose source publishes no duration (blank duration_basis) rank on
         quality and cost; metrics_used says which metrics each rank used.
compare  Match two captures of the same source and dataset by identity
         (view, benchmark, model id, provider, effort, harness) and report raw
         values and deltas. Refuses any matched pair whose metric bases differ.
         A changed benchmark version sets version_changed and leaves deltas blank.
Outputs must be under results/collections/ and outside every completed capture.

Inputs are capture directories or observations.csv files under results/collections/.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import io
import os
from pathlib import Path
import sys
import tempfile

from collection_common import (
    Archive, CAPTURE_MARKER, CollectionError, OBSERVATION_FIELDS, OBSERVATIONS_NAME, ROOT, read_capture, read_observations,
)
from rank_models import format_score, normalize

GROUP_FIELDS = ("source", "dataset", "capture_id", "view", "benchmark", "benchmark_version", "harness",
                "quality_metric", "quality_scale", "cost_basis", "duration_basis")
# Fields that must match for a compare pair; capture and version may differ.
BASIS_FIELDS = tuple(f for f in GROUP_FIELDS if f not in ("capture_id", "benchmark_version"))
IDENTITY_FIELDS = ("view", "benchmark", "model_id", "provider", "effort", "harness")
METRICS = {  # observation column -> (normalized column, higher is better)
    "quality_value": ("quality_normalized", True),
    "cost_usd_per_task": ("cost_normalized", False),
    "duration_seconds_per_task": ("duration_normalized", False),
}
RANK_FIELDS = ("group", "rank", "minmax_score", "metrics_used", *(n for n, _ in METRICS.values()))


def observations_path(path: Path) -> Path:
    return path / OBSERVATIONS_NAME if path.is_dir() else path


def group_label(row: dict[str, str]) -> str:
    return " | ".join(row[field] or "-" for field in GROUP_FIELDS)


def metric(row: dict[str, str], column: str) -> Fraction | None:
    return Fraction(Decimal(row[column])) if row[column] != "" else None


def rank_group(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    used = [c for c in METRICS if c != "duration_seconds_per_task" or rows[0]["duration_basis"]]
    complete = [(row, {c: metric(row, c) for c in used}) for row in rows]
    rankable = [(row, values) for row, values in complete if None not in values.values()]
    unranked = [row for row, values in complete if None in values.values()]
    bounds = {c: (min(v[c] for _, v in rankable), max(v[c] for _, v in rankable)) for c in used} if rankable else {}

    scored = []
    for row, values in rankable:
        normalized = {METRICS[c][0]: normalize(values[c], *bounds[c], METRICS[c][1]) for c in used}
        score = sum(normalized.values()) * 100 / len(used)
        key = (-score, -values["quality_value"], values.get("duration_seconds_per_task", 0),
               values["cost_usd_per_task"], row["model_name"], row["model_id"], row["provider"], row["effort"])
        scored.append((key, score, normalized, row))
    scored.sort(key=lambda entry: entry[0])

    label, metrics_used = group_label(rows[0]), "+".join(c.split("_")[0] for c in used)
    out = []
    for rank, (_, score, normalized, row) in enumerate(scored, start=1):
        out.append({"group": label, "rank": str(rank), "minmax_score": format_score(score),
                    "metrics_used": metrics_used,
                    **{name: format_score(normalized[name]) if name in normalized else ""
                       for name, _ in METRICS.values()}, **row})
    for row in unranked:
        out.append({"group": label, "rank": "", "minmax_score": "", "metrics_used": metrics_used,
                    **{name: "" for name, _ in METRICS.values()}, **row})
    return out


def rank(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[tuple, list] = {}
    seen = set()
    for row in rows:
        identity = tuple(row[f] for f in (*GROUP_FIELDS, *IDENTITY_FIELDS))
        if identity in seen:
            raise CollectionError(f"Duplicate observation {row['model_id']!r} in group {group_label(row)}; "
                                  "was the same capture given twice?")
        seen.add(identity)
        groups.setdefault(tuple(row[f] for f in GROUP_FIELDS), []).append(row)
    return {group_label(members[0]): rank_group(members) for _, members in sorted(groups.items())}


def compare(old: list[dict[str, str]], new: list[dict[str, str]]) -> list[dict[str, str]]:
    if {(r["source"], r["dataset"]) for r in old} != {(r["source"], r["dataset"]) for r in new}:
        raise CollectionError("Compare needs two captures of the same source and dataset")

    def index(rows):
        result = {}
        for r in rows:
            key = tuple(r[f] for f in IDENTITY_FIELDS)
            if key in result:
                raise CollectionError(f"Duplicate identity {key} in one capture")
            result[key] = r
        return result
    old_index, new_index = index(old), index(new)
    for key in old_index.keys() & new_index.keys():
        a_basis = tuple(old_index[key][f] for f in BASIS_FIELDS)
        b_basis = tuple(new_index[key][f] for f in BASIS_FIELDS)
        if a_basis != b_basis:
            raise CollectionError(f"Refusing to compare unlike data for {key}: {a_basis} vs {b_basis}")
    out = []
    for key in sorted(old_index.keys() | new_index.keys()):
        a, b = old_index.get(key), new_index.get(key)
        row = dict(zip(IDENTITY_FIELDS, key))
        row["model_name"] = (b or a)["model_name"]
        row["status"] = "both" if a and b else "only_old" if a else "only_new"
        row["old_capture"], row["new_capture"] = (a or {}).get("capture_id", ""), (b or {}).get("capture_id", "")
        row["old_benchmark_version"] = (a or {}).get("benchmark_version", "")
        row["new_benchmark_version"] = (b or {}).get("benchmark_version", "")
        row["version_changed"] = "yes" if a and b and a["benchmark_version"] != b["benchmark_version"] else ""
        for column in METRICS:
            old_value, new_value = (a or {}).get(column, ""), (b or {}).get(column, "")
            row[f"old_{column}"], row[f"new_{column}"] = old_value, new_value
            row[f"delta_{column}"] = (format(Decimal(new_value) - Decimal(old_value), "f")
                                      if old_value != "" and new_value != "" and not row["version_changed"] else "")
        row["changed"] = "yes" if (row["status"] != "both" or row["version_changed"] or any(
            row[f"old_{c}"] != row[f"new_{c}"] and not (row[f"delta_{c}"] and Decimal(row[f"delta_{c}"]) == 0)
            for c in METRICS)) else ""
        out.append(row)
    return out


def write_csv(archive: Archive, path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    target = archive.check_target(path)
    for folder in (target, *target.parents):
        if (folder / CAPTURE_MARKER).is_file():
            raise CollectionError(f"Refusing to write inside completed capture {folder}")
        if folder == archive.root:
            break
    target.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    fd, temp = tempfile.mkstemp(prefix=".ranking-", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as file:
            file.write(buffer.getvalue())
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=ROOT, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    rank_cmd = commands.add_parser("rank", help="Rank one or more captures.")
    rank_cmd.add_argument("inputs", nargs="*", type=Path, help="Capture dirs or observations.csv files.")
    rank_cmd.add_argument("--latest", metavar="SOURCE/DATASET", help="Use the latest complete capture.")
    rank_cmd.add_argument("--output", type=Path,
                          help="Ranked CSV. Default for one capture: "
                               "results/collections/rankings/<source>/<dataset>/<capture-id>.csv")
    rank_cmd.add_argument("--top", type=int, default=5, help="Rows to print per group (default 5).")
    compare_cmd = commands.add_parser("compare", help="Compare two captures of the same source and dataset.")
    compare_cmd.add_argument("old", type=Path)
    compare_cmd.add_argument("new", type=Path)
    compare_cmd.add_argument("--output", type=Path, required=True, help="Comparison CSV under results/collections/.")
    args = parser.parse_args()
    archive = Archive(args.repo)

    try:
        if args.command == "compare":
            rows = compare(read_observations(observations_path(args.old)), read_observations(observations_path(args.new)))
            write_csv(archive, args.output, rows, list(rows[0]) if rows else list(IDENTITY_FIELDS))
            changed = sum(1 for r in rows if r["changed"])
            print(f"Compared {len(rows)} identities; {changed} added, removed, or changed. Wrote {args.output}.")
            return

        inputs = list(args.inputs)
        if args.latest:
            source, _, dataset = args.latest.partition("/")
            latest = archive.latest_capture(source, dataset)
            if latest is None:
                raise CollectionError(f"No complete capture for {args.latest}")
            inputs.append(latest)
        if not inputs:
            raise CollectionError("Give capture inputs or --latest SOURCE/DATASET")
        rows = [row for path in inputs for row in read_observations(observations_path(path))]
        output = args.output
        if output is None:
            if len(inputs) != 1 or not inputs[0].is_dir():
                raise CollectionError("Several inputs or a bare CSV need --output")
            meta = read_capture(inputs[0])
            output = archive.root / "rankings" / meta["source"] / meta["dataset"] / f"{meta['capture_id']}.csv"
        groups = rank(rows)
        ranked = [row for members in groups.values() for row in members]
        write_csv(archive, output, ranked, [*RANK_FIELDS, *OBSERVATION_FIELDS])
        for label, members in groups.items():
            done = [m for m in members if m["rank"]]
            print(f"\n[{label}] ranked {len(done)}, unranked {len(members) - len(done)} (metrics {members[0]['metrics_used']})")
            for m in done[:args.top]:
                print(f"  {m['rank']:>3} {m['minmax_score']:>10}  {m['model_name'] or m['model_id']}"
                      f"  {m['provider']} {m['effort']} {m['harness']}".rstrip())
        print(f"\nWrote {output}.")
    except (CollectionError, OSError, csv.Error, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())

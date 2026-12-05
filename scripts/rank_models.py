#!/usr/bin/env python3
"""Rank model variants from an Artificial Analysis leaderboard snapshot."""

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = ROOT / "data/snapshots/artificial-analysis"
RANKING_DIR = ROOT / "data/rankings/artificial-analysis"
SNAPSHOT_PATTERN = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]-llm-leaderboard-reasoning.csv"
METRICS = {
    "intelligence_index": ("intelligence_normalized", True),
    "time_per_task_minutes": ("speed_normalized", False),
    "cost_per_task_usd": ("cost_normalized", False),
}
SCORE_FIELDS = ["rank", "minmax_score", *(field for field, _ in METRICS.values())]


@dataclass
class ModelVariant:
    source: dict[str, str]
    metrics: dict[str, Fraction]


def latest_snapshot() -> Path:
    snapshot = max((path for path in SNAPSHOT_DIR.glob(SNAPSHOT_PATTERN) if path.is_file()), default=None)
    if snapshot is None:
        raise ValueError(f"No dated leaderboard snapshots in {SNAPSHOT_DIR}")
    return snapshot


def read_metric(value: str, column: str, line: int) -> Fraction | None:
    value = value.strip()
    if value in {"", "--", "—"}:
        return None
    try:
        number = Decimal(value)
        if number.is_finite() and number >= 0:
            return Fraction(number)
    except InvalidOperation:
        pass
    raise ValueError(f"CSV line {line}: {column} must be a finite, non-negative number, got {value!r}")


def read_snapshot(path: Path) -> tuple[list[str], list[ModelVariant], int]:
    variants = []
    skipped = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        missing = {"display_name", *METRICS} - set(fields)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)) or set(SCORE_FIELDS).intersection(fields):
            raise ValueError("Expected an unranked snapshot with unique CSV columns")

        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"CSV line {reader.line_num}: row width differs from the header")
            metrics = {}
            for column in METRICS:
                value = read_metric(row[column], column, reader.line_num)
                if value is not None:
                    metrics[column] = value
            if len(metrics) == len(METRICS):
                variants.append(ModelVariant(row, metrics))
            else:
                skipped += 1

    if not variants:
        raise ValueError("No model variants have all three ranking metrics")
    return fields, variants, skipped


def normalize(value: Fraction, low: Fraction, high: Fraction, higher_is_better: bool) -> Fraction:
    if high == low:
        return Fraction(1, 2)
    distance_from_worst = value - low if higher_is_better else high - value
    return distance_from_worst / (high - low)


def format_score(value: Fraction) -> str:
    rounded = Decimal(round(value * 1_000_000)).scaleb(-6)
    return f"{rounded:.6f}"


def rank_variants(variants: list[ModelVariant]) -> list[dict[str, str]]:
    bounds = {}
    for column in METRICS:
        values = [variant.metrics[column] for variant in variants]
        bounds[column] = min(values), max(values)

    scored = []
    for variant in variants:
        normalized = {
            field: normalize(variant.metrics[column], *bounds[column], higher_is_better)
            for column, (field, higher_is_better) in METRICS.items()
        }
        score = sum(normalized.values()) * 100 / len(METRICS)
        tie_breakers = (
            -score,
            -variant.metrics["intelligence_index"],
            variant.metrics["time_per_task_minutes"],
            variant.metrics["cost_per_task_usd"],
            variant.source["display_name"],
        )
        scored.append((tie_breakers, {
            "minmax_score": format_score(score),
            **{field: format_score(value) for field, value in normalized.items()},
            **variant.source,
        }))

    scored.sort(key=lambda entry: entry[0])
    return [{"rank": str(rank), **row} for rank, (_, row) in enumerate(scored, start=1)]


def write_ranking(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as file:
            temp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=[*SCORE_FIELDS, *fields])
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Snapshot CSV. Defaults to the latest dated snapshot.")
    parser.add_argument("--output", type=Path, help="Ranked CSV. Defaults to data/rankings/artificial-analysis/.")
    args = parser.parse_args()

    try:
        snapshot = args.input or latest_snapshot()
        output = args.output or RANKING_DIR / f"{snapshot.stem}-ranked.csv"
        if snapshot.resolve() == output.resolve():
            raise ValueError("Input and output are the same file")
        fields, variants, skipped = read_snapshot(snapshot)
        ranking = rank_variants(variants)
        write_ranking(output, fields, ranking)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Ranked {len(ranking)} variants from {snapshot}.")
    print(f"Skipped {skipped} variants with missing ranking metrics.")
    print(f"Wrote {output}.")


if __name__ == "__main__":
    main()

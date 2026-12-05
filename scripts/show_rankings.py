#!/usr/bin/env python3
"""Show an Artificial Analysis model ranking as a Markdown table."""

import argparse
import csv
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RANKING_DIR = ROOT / "data/rankings/artificial-analysis"
RANKING_PATTERN = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]-llm-leaderboard-reasoning-ranked.csv"
TABLE_COLUMNS = {
    "rank": "Overall rank",
    "display_name": "Model + effort",
    "intelligence_index": "Intelligence",
    "time_per_task_minutes": "Time per task (min)",
    "cost_per_task_usd": "Cost per task (USD)",
    "minmax_score": "Minmax score",
}
REQUIRED_COLUMNS = {"model_developer", "model", *TABLE_COLUMNS}
MARKDOWN_ESCAPES = str.maketrans({character: f"\\{character}" for character in "\\|*_~`[]"})


def latest_ranking() -> Path:
    ranking = max((path for path in RANKING_DIR.glob(RANKING_PATTERN) if path.is_file()), default=None)
    if ranking is None:
        raise ValueError(f"No dated ranking CSVs in {RANKING_DIR}")
    return ranking


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def read_ranking(path: Path) -> list[dict[str, str]]:
    ranked_rows = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        missing = REQUIRED_COLUMNS - set(fields)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError("Expected unique CSV columns")

        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"CSV line {reader.line_num}: row width differs from the header")
            try:
                rank = int(row["rank"])
                if rank < 1:
                    raise ValueError
            except ValueError:
                raise ValueError(f"CSV line {reader.line_num}: rank must be a positive integer") from None
            ranked_rows.append((rank, row))

    ranked_rows.sort(key=lambda item: item[0])
    return [row for _, row in ranked_rows]


def markdown_cell(value: str) -> str:
    return escape(" ".join(value.splitlines()).strip(), quote=False).translate(MARKDOWN_ESCAPES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Ranked CSV. Defaults to the latest dated ranking.")
    parser.add_argument("--top", type=positive_integer, default=10, help="Maximum rows to show. Defaults to 10.")
    parser.add_argument("--developer", default="", help="Developer name to match, ignoring case.")
    parser.add_argument("--model", default="", help="Substring of the model name, ignoring case.")
    args = parser.parse_args()

    try:
        rows = read_ranking(args.input or latest_ranking())
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")

    developer = args.developer.strip().casefold()
    model = args.model.strip().casefold()
    rows = [
        row for row in rows
        if (not developer or row["model_developer"].strip().casefold() == developer)
        and model in row["model"].casefold()
    ][:args.top]

    if not rows:
        print("No ranking rows match the filters.")
        return

    print("| " + " | ".join(TABLE_COLUMNS.values()) + " |")
    print("| ---: | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print("| " + " | ".join(markdown_cell(row[column]) for column in TABLE_COLUMNS) + " |")


if __name__ == "__main__":
    main()

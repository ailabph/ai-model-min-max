#!/usr/bin/env python3
"""Convert an authorized Artificial Analysis CSV or saved v2 models JSON into a snapshot."""

import argparse
import csv
from datetime import date, datetime
from decimal import Decimal, DecimalException
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data/snapshots/artificial-analysis"
SNAPSHOT_FIELDS = (
    "captured_at", "source_url", "reasoning_filter", "status_filter", "model_developer",
    "model", "variant", "reasoning_effort", "display_name", "intelligence_index",
    "cost_per_task_usd", "time_per_task_minutes", "first_answer_token_seconds",
    "context_window", "model_url", "providers_url",
)
BENCHMARK_FIELDS = ("intelligence_index", "cost_per_task_usd", "time_per_task_minutes")
RANKING_FIELDS = {"rank", "minmax_score", "intelligence_normalized", "speed_normalized", "cost_normalized"}
EXTRA_FIELDS = ("intelligence_index_version", "reasoning_model")
CSV_ALIASES = {
    "name": "display_name",
    "model_name": "model",
    "developer": "model_developer",
    "artificial_analysis_intelligence_index": "intelligence_index",
    "cost_per_intelligence_index_task_usd": "cost_per_task_usd",
    "time_per_intelligence_index_task_minutes": "time_per_task_minutes",
    "time_per_task_min": "time_per_task_minutes",
    "first_answer_token_s": "first_answer_token_seconds",
    "time_to_first_answer_token_s": "first_answer_token_seconds",
    "time_to_first_answer_token_seconds": "first_answer_token_seconds",
}
API_URL = "https://artificialanalysis.ai/api/v2/language/models"
MISSING_METRIC = {"", "--", "—", "–", "-", "na", "n/a", "null"}
GROUPED_NUMBER = re.compile(r"[+]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")


def csv_field(header: str) -> str:
    field = re.sub(r"[^a-z0-9]+", "_", header.casefold().replace("$", " usd ")).strip("_")
    return CSV_ALIASES.get(field, field)


def check_number(value: str, field: str, where: str) -> Decimal:
    try:
        number = Decimal(value)
        if number.is_finite() and number >= 0:
            return number
    except DecimalException:
        pass
    raise ValueError(f"{where}: {field} must be a finite, non-negative number, got {value!r}")


def csv_metric(value: str, field: str, where: str) -> str:
    number = value.strip()
    if number.casefold() in MISSING_METRIC:
        return number if number in {"--", "—"} else ""
    if field == "cost_per_task_usd":
        number = number.removeprefix("$").lstrip()
    if GROUPED_NUMBER.fullmatch(number):
        number = number.replace(",", "")
    check_number(number, field, where)
    return number


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        fields = [csv_field(header) for header in next(reader, [])]
        field_names = set(fields)
        if len(fields) != len(field_names) or "" in field_names:
            raise ValueError("CSV header has duplicate or empty columns")
        if RANKING_FIELDS.intersection(field_names):
            raise ValueError("Expected an unranked Artificial Analysis CSV")
        missing = set(BENCHMARK_FIELDS) - field_names
        if not {"display_name", "model"}.intersection(field_names):
            missing.add("model or display_name")
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        rows = []
        for values in reader:
            if not values:
                continue
            where = f"CSV line {reader.line_num}"
            if len(values) != len(fields):
                raise ValueError(f"{where}: row width differs from the header")
            row = {field: value for field, value in zip(fields, values)
                   if field in SNAPSHOT_FIELDS or field in EXTRA_FIELDS}
            if not row.get("display_name", "").strip():
                model = row.get("model", "").strip()
                if not model:
                    raise ValueError(f"{where}: model name is empty")
                suffix = row.get("variant", "").strip() or row.get("reasoning_effort", "").strip()
                lower_suffix = suffix.casefold()
                if suffix and not model.casefold().endswith((f" {lower_suffix}", f" ({lower_suffix})")):
                    model = f"{model} {suffix}"
                row["display_name"] = model
            if not row.get("model", "").strip():
                row["model"] = row["display_name"]
            for field in (*BENCHMARK_FIELDS, "first_answer_token_seconds"):
                if field in row:
                    row[field] = csv_metric(row[field], field, where)
            rows.append(row)
    return rows


def json_object(value: object, where: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a JSON object or null")
    return value


def json_number(value: object, where: str) -> str:
    if value is None:
        return ""
    if type(value) not in (int, Decimal):
        raise ValueError(f"{where} must be a JSON number or null")
    text = str(value)
    check_number(text, where, "API response")
    return text


def read_api_json(path: Path) -> tuple[list[dict[str, str]], str]:
    with path.open(encoding="utf-8-sig") as file:
        payload = json_object(json.load(file, parse_float=Decimal), "API response")
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError("Expected a saved Artificial Analysis v2 language models response with a data array")

    index_field = "artificial_analysis_intelligence_index"
    cost_field = f"{index_field}_cost"
    version = json_number(payload.get("intelligence_index_version"), "intelligence_index_version")
    full_response = "intelligence_index_evaluations" in payload
    rows = []
    for index, item in enumerate(data, start=1):
        where = f"API model {index}"
        item = json_object(item, where)
        name = item.get("name")
        evaluations = json_object(item.get("evaluations"), f"{where}.evaluations")
        if not isinstance(name, str) or not name.strip() or index_field not in evaluations:
            raise ValueError(f"{where}: expected a model name and {index_field} evaluation")
        if cost_field not in item or "performance_v3" not in item:
            raise ValueError(f"{where}: expected v2 intelligence index cost and performance_v3 fields")

        cost = json_object(item[cost_field], f"{where} intelligence index cost")
        task_cost = json_object(cost.get("cost_per_task"), f"{where}.cost_per_task")
        performance = json_object(item["performance_v3"], f"{where}.performance_v3")
        full_response = full_response or "reasoning_model" in item or "time_per_task_seconds" in performance
        # The v2 API reports weighted Intelligence Index task time in seconds.
        # API latency and throughput do not supply this value when it is absent.
        seconds = json_number(performance.get("time_per_task_seconds"), f"{where}.time_per_task_seconds")
        minutes = str(Decimal(seconds) / 60) if seconds else ""
        creator = json_object(item.get("model_creator"), f"{where}.model_creator").get("name")
        if creator is not None and not isinstance(creator, str):
            raise ValueError(f"{where}.model_creator.name must be text")
        row = {
            "model": name,
            "display_name": name,
            "model_developer": creator or "",
            "intelligence_index": json_number(evaluations[index_field], f"{where}.{index_field}"),
            "cost_per_task_usd": json_number(task_cost.get("total_cost"), f"{where} cost per task"),
            "time_per_task_minutes": minutes,
            "first_answer_token_seconds": json_number(
                performance.get("mean_time_to_first_answer_token_seconds"),
                f"{where}.mean_time_to_first_answer_token_seconds",
            ),
            "context_window": json_number(item.get("context_window_tokens"), f"{where}.context_window_tokens"),
        }
        if "intelligence_index_version" in payload:
            row["intelligence_index_version"] = version
        if "reasoning_model" in item:
            reasoning_model = item["reasoning_model"]
            if not isinstance(reasoning_model, bool):
                raise ValueError(f"{where}.reasoning_model must be a boolean")
            row["reasoning_model"] = "true" if reasoning_model else "false"
        rows.append(row)

    # Paid credentials also receive the free response shape at /models/free.
    source_url = API_URL if full_response else f"{API_URL}/free"
    pagination = json_object(payload.get("pagination"), "API response pagination")
    page = pagination.get("page", 1)
    if type(page) is int and page > 1:
        source_url = f"{source_url}?page={page}"
    return rows, source_url


def capture_date(value: str, where: str) -> date:
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        raise ValueError(f"{where} must be an ISO 8601 date or timestamp, got {value!r}") from None


def add_metadata(rows: list[dict[str, str]], captured_at: str | None, source_url: str | None) -> set[date]:
    if captured_at is not None:
        capture_date(captured_at, "--captured-at")
    elif not any(row.get("captured_at", "").strip() for row in rows):
        captured_at = datetime.now(ZoneInfo("Asia/Manila")).date().isoformat()

    dates = set()
    for index, row in enumerate(rows, start=1):
        if captured_at and not row.get("captured_at", "").strip():
            row["captured_at"] = captured_at
        if row.get("captured_at", "").strip():
            dates.add(capture_date(row["captured_at"], f"Row {index} captured_at"))
        if source_url and not row.get("source_url", "").strip():
            row["source_url"] = source_url
    return dates


def write_snapshot(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [*SNAPSHOT_FIELDS, *(field for field in EXTRA_FIELDS if any(field in row for row in rows))]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as file:
            temp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        # Publish the complete file without replacing any existing path.
        os.link(temp_path, path)
    except FileExistsError:
        raise ValueError(f"Output already exists: {path}. Choose another --output path.") from None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Authorized leaderboard CSV or saved v2 language models JSON.")
    parser.add_argument(
        "--output", type=Path,
        help="Snapshot path. Defaults to the dated reasoning snapshot for CSV. Required for saved API responses.",
    )
    parser.add_argument(
        "--captured-at",
        help="ISO date or timestamp for missing capture metadata. Defaults to the Manila date if none is recorded.",
    )
    parser.add_argument("--source-url", help="Source URL for rows that lack one.")
    args = parser.parse_args()

    try:
        source_url = args.source_url
        suffix = args.input.suffix.lower()
        if suffix == ".csv":
            rows = read_csv(args.input)
        elif suffix == ".json":
            if args.output is None:
                raise ValueError("Saved API responses require --output. They may cover a subset of models.")
            rows, api_source_url = read_api_json(args.input)
            source_url = source_url or api_source_url
        else:
            raise ValueError("Expected a .csv or .json input")
        if not rows:
            raise ValueError("Input has no model rows")
        dates = add_metadata(rows, args.captured_at, source_url)
        output = args.output
        if output is None:
            if len(dates) != 1:
                raise ValueError("Input spans multiple capture dates. Specify --output.")
            for field, expected in (("reasoning_filter", "reasoning"), ("status_filter", "current")):
                if any(row.get(field, "").strip().casefold() not in {"", expected} for row in rows):
                    raise ValueError(f"Input has non-{expected} scope in {field}. Specify --output.")
            output = SNAPSHOT_DIR / f"{dates.pop().isoformat()}-llm-leaderboard-reasoning.csv"
        write_snapshot(output, rows)
    except (OSError, ValueError, csv.Error, DecimalException, ZoneInfoNotFoundError) as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Imported {len(rows)} model variants into {output}.")


if __name__ == "__main__":
    main()

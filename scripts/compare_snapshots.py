#!/usr/bin/env python3
"""Compare two dated Artificial Analysis and OpenRouter snapshots."""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Callable
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path


SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data/snapshots"
SOURCES = {
    "artificial-analysis": ("Artificial Analysis", "llm-leaderboard-reasoning"),
    "openrouter": ("OpenRouter", "model-prices"),
}
BENCHMARK_FIELDS = {
    "intelligence_index": "Intelligence Index",
    "cost_per_task_usd": "Task cost (USD)",
    "time_per_task_minutes": "Task time (minutes)",
    "first_answer_token_seconds": "First answer token (seconds)",
}
PRICE_FIELDS = {
    "listed_input_usd_per_million_tokens": "Listed input (USD per million tokens)",
    "listed_output_usd_per_million_tokens": "Listed output (USD per million tokens)",
    "listed_cache_read_usd_per_million_tokens": "Listed cache read (USD per million tokens)",
    "listed_cache_write_usd_per_million_tokens": "Listed cache write (USD per million tokens)",
    "discount_fraction": "Discount fraction",
}
OVERRIDE_FIELD = "price_overrides_usd_per_token_json"
MISSING_VALUES = {"", "--", "—"}

Row = dict[str, str]
Key = tuple[str, ...]


def snapshot_date(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected a date in YYYY-MM-DD format, got {value!r}")


def read_snapshot(path: Path, required_fields: set[str]) -> list[Row]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        missing = required_fields - set(fields)
        if missing:
            raise ValueError(f"{path}: missing CSV columns {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate CSV columns")

        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: row width differs from the header")
            rows.append({field: value.strip() for field, value in row.items()})
        return rows


def variant_name_key(row: Row) -> Key | None:
    variant = row.get("variant", "") or row.get("reasoning_effort", "")
    if model := row.get("model", ""):
        return ("model", row.get("model_developer", ""), model, variant)
    if display_name := row.get("display_name", ""):
        return ("display", row.get("model_developer", ""), display_name, variant)
    return None


def variant_display_key(row: Row) -> Key | None:
    if display_name := row.get("display_name", ""):
        return (row.get("model_developer", ""), display_name)
    return None


def variant_key(row: Row) -> Key:
    if model_url := row.get("model_url", ""):
        variant = row.get("variant", "") or row.get("reasoning_effort", "")
        return ("url", model_url.rstrip("/"), variant)
    if name_key := variant_name_key(row):
        return name_key
    raise ValueError("Model variant is missing a model URL, model name, and display name")


def route_key(row: Row) -> Key:
    model_id = row["openrouter_model_id"]
    if model_id:
        for field in ("endpoint_tag", "endpoint_name", "provider"):
            if value := row.get(field, ""):
                return (model_id, field, value)
    raise ValueError("Provider route requires an OpenRouter model ID and an endpoint identifier")


def unique_rows(entries: list[tuple[Key, Row]]) -> dict[Key, Row]:
    index = {}
    for key, row in entries:
        if key in index:
            raise ValueError(f"Duplicate snapshot identity: {' / '.join(part for part in key if part)}")
        index[key] = row
    return index


def index_benchmarks(older: list[Row], newer: list[Row]) -> tuple[dict[Key, Row], dict[Key, Row]]:
    before = unique_rows([(variant_key(row), row) for row in older])
    after = unique_rows([(variant_key(row), row) for row in newer])

    def unmatched_names(
        index: dict[Key, Row], other: dict[Key, Row], key_for_row: Callable[[Row], Key | None]
    ) -> dict[Key, Key]:
        candidates: dict[Key, list[Key]] = {}
        for key, row in index.items():
            if name := key_for_row(row):
                candidates.setdefault(name, []).append(key)
        return {name: keys[0] for name, keys in candidates.items() if len(keys) == 1 and keys[0] not in other}

    # Match unique names across dates when a flat export omits a URL or base model.
    for key_for_row in (variant_name_key, variant_display_key):
        old_names = unmatched_names(before, after, key_for_row)
        new_names = unmatched_names(after, before, key_for_row)
        for name in old_names.keys() & new_names.keys():
            old_key, new_key = old_names[name], new_names[name]
            if old_key[0] != "url" or new_key[0] != "url":
                after[old_key] = after.pop(new_key)
    return before, after


def index_routes(older: list[Row], newer: list[Row]) -> tuple[dict[Key, Row], dict[Key, Row]]:
    qualifiers = ("route_variant", "service_tier", "quantization")
    older_keys = [(route_key(row), row) for row in older]
    newer_keys = [(route_key(row), row) for row in newer]

    def duplicate_keys(entries: list[tuple[Key, Row]]) -> set[Key]:
        return {key for key, count in Counter(key for key, _ in entries).items() if count > 1}

    def append_fields(
        entries: list[tuple[Key, Row]], keys: set[Key], fields: tuple[str, ...]
    ) -> list[tuple[Key, Row]]:
        return [
            (key + tuple(row.get(field, "") for field in fields) if key in keys else key, row)
            for key, row in entries
        ]

    # Add the same qualifiers to both dates when either date has a shared tag.
    shared_tags = duplicate_keys(older_keys) | duplicate_keys(newer_keys)
    older_keys = append_fields(older_keys, shared_tags, qualifiers)
    newer_keys = append_fields(newer_keys, shared_tags, qualifiers)
    shared_qualifiers = duplicate_keys(older_keys) | duplicate_keys(newer_keys)
    return (
        unique_rows(append_fields(older_keys, shared_qualifiers, ("endpoint_name", "provider"))),
        unique_rows(append_fields(newer_keys, shared_qualifiers, ("endpoint_name", "provider"))),
    )


def numeric_text(value: str) -> Decimal | str:
    try:
        parsed = Decimal(value)
        if parsed.is_finite():
            return parsed
    except InvalidOperation:
        pass
    return value


def number(row: Row, field: str) -> Decimal | None:
    value = row.get(field, "")
    if value in MISSING_VALUES:
        return None
    parsed = numeric_text(value)
    if isinstance(parsed, Decimal):
        return parsed
    name = row.get("display_name") or row.get("openrouter_model_id") or row.get("model", "row")
    raise ValueError(f"{name}: invalid {field} value {value!r}")


def display_number(value: Decimal | None) -> str:
    if value is None:
        return "missing"
    if value == 0:
        return "0"
    display = format(value, "f")
    return display.rstrip("0").rstrip(".") if "." in display else display


def numeric_changes(older: Row, newer: Row, fields: dict[str, str]) -> list[str]:
    changes = []
    for field, label in fields.items():
        before, after = number(older, field), number(newer, field)
        if field == "intelligence_index":
            old_version = older.get("intelligence_index_version", "")
            new_version = newer.get("intelligence_index_version", "")
            if (
                old_version not in MISSING_VALUES
                and new_version not in MISSING_VALUES
                and numeric_text(old_version) != numeric_text(new_version)
            ):
                changes.append(
                    f"{label} {display_number(before)} (version {old_version}) → "
                    f"{display_number(after)} (version {new_version}). Delta unavailable across versions."
                )
                continue
        if before == after:
            continue
        change = f"{label} {display_number(before)} → {display_number(after)}"
        if before is not None and after is not None:
            delta = after - before
            sign = "+" if delta > 0 else ""
            change += f" ({sign}{display_number(delta)})"
        changes.append(change)
    return changes


def normalized_overrides(value: str) -> object:
    def normalize_numbers(item: object) -> object:
        if isinstance(item, dict):
            return {key: normalize_numbers(value) for key, value in item.items()}
        if isinstance(item, list):
            return [normalize_numbers(value) for value in item]
        return numeric_text(item) if isinstance(item, str) else item

    return normalize_numbers(json.loads(value, parse_float=Decimal)) if value else []


def free_route(row: Row) -> bool:
    flag = row.get("zero_token_price", "").lower()
    if flag not in MISSING_VALUES:
        if flag in {"true", "false"}:
            return flag == "true"
        raise ValueError(f"{row['openrouter_model_id']}: invalid zero_token_price value {flag!r}")
    return number(row, "listed_input_usd_per_million_tokens") == number(
        row, "listed_output_usd_per_million_tokens"
    ) == 0


def variant_label(row: Row) -> str:
    label = row.get("display_name") or " ".join(
        filter(None, (row.get("model") or row.get("model_url"), row.get("variant") or row.get("reasoning_effort")))
    )
    return f"[{label}]({row['model_url']})" if row.get("model_url") else label


def route_label(key: Key, row: Row) -> str:
    model_id, _, endpoint, *qualifiers = key
    details = [row.get("provider", ""), row.get("service_tier", "")]
    if qualifiers:
        details.extend([row.get("route_variant", ""), row.get("quantization", "")])
    if len(qualifiers) > 3:
        details.append(row.get("endpoint_name", ""))
    annotations = ", ".join(detail for detail in details if detail and detail != endpoint)
    label = f"`{model_id}` / `{endpoint}`"
    return f"{label} ({annotations})" if annotations else label


def section(title: str, entries: list[str]) -> str:
    body = "\n".join(f"- {entry}" for entry in entries) if entries else "None."
    return f"### {title} ({len(entries)})\n\n{body}"


def change_entry(label: str, changes: list[str]) -> str:
    return "\n  - ".join([label, *changes])


def compare_benchmarks(older: list[Row], newer: list[Row]) -> list[str]:
    before, after = index_benchmarks(older, newer)
    changed = []
    for key in before.keys() & after.keys():
        changes = numeric_changes(before[key], after[key], BENCHMARK_FIELDS)
        if changes:
            changed.append(change_entry(variant_label(after[key]), changes))
    return [
        section("New model variants", sorted(variant_label(after[key]) for key in after.keys() - before.keys())),
        section("Removed model variants", sorted(variant_label(before[key]) for key in before.keys() - after.keys())),
        section("Raw benchmark changes", sorted(changed)),
    ]


def compare_prices(older: list[Row], newer: list[Row]) -> list[str]:
    before, after = index_routes(older, newer)
    changed = []
    status_changes = []
    for key in before.keys() & after.keys():
        label = route_label(key, after[key])
        changes = numeric_changes(before[key], after[key], PRICE_FIELDS)
        old_overrides = before[key].get(OVERRIDE_FIELD, "")
        new_overrides = after[key].get(OVERRIDE_FIELD, "")
        if normalized_overrides(old_overrides) != normalized_overrides(new_overrides):
            changes.append(
                f"Scheduled price overrides (USD per token) "
                f"`{old_overrides or 'missing'}` → `{new_overrides or 'missing'}`"
            )
        if changes:
            changed.append(change_entry(label, changes))

        old_status = before[key].get("endpoint_status_code") or "missing"
        new_status = after[key].get("endpoint_status_code") or "missing"
        if old_status != new_status:
            status_changes.append(change_entry(label, [f"Endpoint status code {old_status} → {new_status}"]))

    old_free = {key for key, row in before.items() if free_route(row)}
    new_free = {key for key, row in after.items() if free_route(row)}
    old_models = {key[0].partition(":")[0] for key in before}
    new_models = {key[0].partition(":")[0] for key in after}
    notes = []
    if old_models != new_models:
        notes.append(
            f"Base model coverage differs across snapshots "
            f"({len(old_models - new_models)} only in the earlier snapshot, "
            f"{len(new_models - old_models)} only in the later snapshot). Route changes reflect the listed rows."
        )
    return [
        *notes,
        section("Provider pricing changes", sorted(changed)),
        section("Provider endpoint status changes", sorted(status_changes)),
        "Free route gains and losses reflect listed zero-token prices.",
        section("Free routes gained", sorted(route_label(key, after[key]) for key in new_free - old_free)),
        section("Free routes lost", sorted(route_label(key, before[key]) for key in old_free - new_free)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oldest", type=snapshot_date, help="Earlier snapshot date (YYYY-MM-DD).")
    parser.add_argument("newest", type=snapshot_date, help="Later snapshot date (YYYY-MM-DD).")
    parser.add_argument("--source", choices=("all", *SOURCES), default="all", help="Source to compare (default: all).")
    parser.add_argument("--snapshot-dir", type=Path, default=SNAPSHOT_DIR, help="Directory containing source subdirectories.")
    args = parser.parse_args()

    if args.oldest > args.newest:
        parser.error("The oldest date must be on or before the newest date")

    sources = SOURCES if args.source == "all" else (args.source,)
    report = [f"# Snapshot comparison from {args.oldest} to {args.newest}"]
    dates = (args.oldest, args.newest)
    comparable = False
    for source in sources:
        name, suffix = SOURCES[source]
        report.append(f"## {name}")
        paths = [args.snapshot_dir / source / f"{day}-{suffix}.csv" for day in dates]
        missing = sorted({day for day, path in zip(dates, paths) if not path.is_file()})
        if missing:
            report.extend(f"Missing snapshot for {day}." for day in missing)
            continue

        if source == "artificial-analysis":
            required = {"intelligence_index", "cost_per_task_usd", "time_per_task_minutes"}
            compare = compare_benchmarks
        else:
            required = {
                "openrouter_model_id",
                "listed_input_usd_per_million_tokens",
                "listed_output_usd_per_million_tokens",
            }
            compare = compare_prices
        try:
            older, newer = (read_snapshot(path, required) for path in paths)
            report.extend(compare(older, newer))
        except (OSError, ValueError, csv.Error) as error:
            parser.exit(1, f"error: {name} ({args.oldest} to {args.newest}): {error}\n")
        comparable = True

    print("\n\n".join(report))
    if not comparable:
        parser.exit(1, "error: No comparable snapshot pair for the selected dates and sources.\n")


if __name__ == "__main__":
    main()

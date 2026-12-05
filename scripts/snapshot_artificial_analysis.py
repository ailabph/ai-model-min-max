#!/usr/bin/env python3
"""Capture Artificial Analysis language models through the official Data API.

Modes (pick one):
  --tier pro    GET /api/v2/language/models       (includes time per task when measured)
  --tier free   GET /api/v2/language/models/free  (no time per task; timing stays blank)
  --check       One small page-1 request: report tier shape, page info, and quota headers. Writes nothing.
  --import-export CSV   Normalize an authorized local export as its own capture. Its timing is
                        never merged into an API capture.

The key comes only from the AA_API_KEY environment variable and is sent only to
https://artificialanalysis.ai. Every page is saved before normalizing. A capture is
published only when pagination completes with one Intelligence Index version.
Retain Artificial Analysis attribution; check reuse rights before publishing results.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from collection_common import (
    Archive, CollectionError, ROOT, StagedCapture, decimal_or_blank, http_get, observation,
    report_publish, sha256_bytes, utc_now,
)
import import_artificial_analysis as legacy

SOURCE = "artificial-analysis"
ORIGIN = "https://artificialanalysis.ai"
ENDPOINTS = {"pro": f"{ORIGIN}/api/v2/language/models", "free": f"{ORIGIN}/api/v2/language/models/free"}
MAX_PAGES = 200
# Account tiers each endpoint may report (API reference, response schema `tier`).
# /models/free always returns the Free shape, whatever the caller's account tier.
ACCOUNT_TIERS = {"pro": {"pro", "commercial"}, "free": {"free", "pro", "commercial"}}
INDEX = "artificial_analysis_intelligence_index"
EFFORT_SUFFIX = re.compile(r"\((minimal|low|medium|high|xhigh|max|ultra|none)(?: effort)?\)\s*$", re.IGNORECASE)
QUOTA_HEADERS = ("x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset", "retry-after")


def derive_effort(name: str) -> tuple[str, str]:
    """Return (effort, effort_source) for a recognized trailing label, else blanks."""
    matches = re.findall(r"\(([^)]*)\)", name)
    match = EFFORT_SUFFIX.search(name)
    if match and len(matches) == 1:
        return match.group(1).lower(), "derived_from_name"
    return "", ""


def fetch_page(url: str, key: str) -> tuple[bytes, dict[str, str]]:
    if urlsplit(url).scheme != "https" or f"{urlsplit(url).scheme}://{urlsplit(url).netloc}" != ORIGIN:
        raise CollectionError(f"Refusing to send the API key outside {ORIGIN}")
    return http_get(url, {"x-api-key": key, "Accept": "application/json"}, secret=True)


def parse_page(data: bytes, expected_page: int, where: str, endpoint: str) -> tuple[dict, list, bool]:
    payload = legacy.json_object(json.loads(data, parse_float=Decimal), where)
    items = payload.get("data")
    if not isinstance(items, list):
        raise CollectionError(f"{where}: expected a data array")
    if not items:
        raise CollectionError(f"{where}: data array is empty")
    account_tier = payload.get("tier")
    if account_tier not in ACCOUNT_TIERS[endpoint]:
        raise CollectionError(f"{where}: tier {account_tier!r} is not valid for the {endpoint} endpoint "
                              f"(expected one of {sorted(ACCOUNT_TIERS[endpoint])})")
    pagination = legacy.json_object(payload.get("pagination"), f"{where}.pagination")
    has_more, page = pagination.get("has_more"), pagination.get("page")
    if not isinstance(has_more, bool):
        raise CollectionError(f"{where}: incomplete paging, pagination.has_more must be a boolean")
    if type(page) is not int or page != expected_page:
        raise CollectionError(f"{where}: incomplete paging, pagination.page is {page!r}, expected {expected_page}")
    total = pagination.get("total_pages")
    if type(total) is not int or total < 1 or page > total or has_more != (page < total):
        raise CollectionError(f"{where}: pagination total_pages={total!r} contradicts page={page} has_more={has_more}")
    if payload.get("intelligence_index_version") is None:
        raise CollectionError(f"{where}: intelligence_index_version is missing")
    return payload, items, has_more


def read_pages(next_page, endpoint: str) -> list[tuple[int, bytes]]:
    """Follow pagination.has_more. ``next_page(n)`` returns page bytes or None when unavailable.

    Every page must report the same account tier and total_pages.
    """
    pages, first = [], None
    for number in range(1, MAX_PAGES + 1):
        data = next_page(number)
        if data is None:
            raise CollectionError(f"Incomplete capture: page {number} is missing after has_more=true")
        payload, _, has_more = parse_page(data, number, f"page {number}", endpoint)
        shape = (payload["tier"], payload["pagination"]["total_pages"])
        first = first or shape
        if shape != first:
            raise CollectionError(f"page {number}: tier/total_pages {shape} differ from page 1 {first}")
        pages.append((number, data))
        if not has_more:
            return pages
    raise CollectionError(f"Pagination exceeded {MAX_PAGES} pages")


def normalize(pages: list[tuple[int, bytes]], tier: str, capture_id: str, captured_at: str,
              dataset: str) -> tuple[list, str]:
    rows, seen, versions = [], set(), set()
    for number, data in pages:
        payload, items, _ = parse_page(data, number, f"page {number}", tier)
        versions.add(legacy.json_number(payload.get("intelligence_index_version"), "intelligence_index_version"))
        for position, item in enumerate(items, start=1):
            where = f"page {number} model {position}"
            item = legacy.json_object(item, where)
            model_id, name = item.get("id"), item.get("name")
            if not isinstance(model_id, str) or not model_id or not isinstance(name, str) or not name.strip():
                raise CollectionError(f"{where}: expected text id and name")
            if model_id in seen:
                raise CollectionError(f"{where}: duplicate id {model_id!r} in one capture")
            seen.add(model_id)
            evaluations = legacy.json_object(item.get("evaluations"), f"{where}.evaluations")
            cost = legacy.json_object(item.get(f"{INDEX}_cost"), f"{where}.{INDEX}_cost")
            task_cost = legacy.json_object(cost.get("cost_per_task"), f"{where}.cost_per_task")
            performance = legacy.json_object(item.get("performance_v3"), f"{where}.performance_v3")
            seconds = ""
            if tier == "pro":
                seconds = legacy.json_number(performance.get("time_per_task_seconds"), f"{where}.time_per_task_seconds")
            effort, effort_source = derive_effort(name)
            creator = legacy.json_object(item.get("model_creator"), f"{where}.model_creator").get("name") or ""
            rows.append(observation(
                source=SOURCE, dataset=dataset, view="intelligence-index",
                capture_id=capture_id, captured_at=captured_at, snapshot_date=captured_at[:10],
                source_url=f"{ENDPOINTS[tier]}?page={number}",
                benchmark=INDEX, benchmark_version="",  # filled below once versions are checked
                model_id=model_id, model_slug=item.get("slug") or "", model_name=name, provider=creator,
                effort=effort, effort_source=effort_source,
                quality_metric="intelligence_index",
                quality_value=legacy.json_number(evaluations.get(INDEX), f"{where}.{INDEX}"), quality_scale="0-100",
                cost_usd_per_task=legacy.json_number(task_cost.get("total_cost"), f"{where}.total_cost"),
                cost_basis="intelligence_index_task_total",
                duration_seconds_per_task=seconds, duration_basis="estimated_benchmark_task",
                duration_raw=f"{seconds} s" if seconds else "", duration_precision="api",
                source_row_ref=f"page-{number:03d}.json#{position}",
            ))
    if len(versions) != 1:
        raise CollectionError(f"Intelligence Index version changed mid-capture: {sorted(versions)}")
    version = versions.pop()
    for row in rows:
        row["benchmark_version"] = version
    return rows, version


def dataset_name(tier: str, fixture: bool) -> str:
    """Fixture runs get their own dataset so they never become the real latest capture."""
    return f"language-models-{tier}-fixture" if fixture else f"language-models-{tier}"


def publish_pages(archive: Archive, pages, tier: str, capture_id: str, origin: str, fixture: bool = False) -> None:
    captured_at = utc_now()
    dataset = dataset_name(tier, fixture)
    rows, version = normalize(pages, tier, capture_id, captured_at, dataset)
    account_tier = json.loads(pages[0][1])["tier"]
    with StagedCapture(archive, SOURCE, dataset, capture_id) as stage:
        for number, data in pages:
            stage.write_bytes(f"page-{number:03d}.json", data)
        stage.write_observations(rows)
        final = stage.publish({
            "source": SOURCE, "dataset": dataset, "capture_id": capture_id, "captured_at": captured_at,
            "tier": tier, "account_tier": account_tier, "fixture": fixture,
            "endpoint": ENDPOINTS[tier], "page_count": len(pages), "origin": origin,
            "intelligence_index_version": version, "row_count": len(rows),
            "timing": "time_per_task_seconds where measured" if tier == "pro"
                      else "not provided by the free endpoint; left blank",
            "attribution": "Source: Artificial Analysis (artificialanalysis.ai)",
        })
    report_publish(final, len(rows))


def import_export(archive: Archive, path: Path, captured_at: str, source_url: str) -> None:
    """Authorized local export: its own capture, its own timing, no cross-capture merge."""
    data = path.read_bytes()
    legacy_rows = legacy.read_csv(path)
    identity = sha256_bytes(data + json.dumps([captured_at, source_url]).encode())
    capture_id = f"{captured_at[:10]}-{identity[:12]}"
    if archive.capture_dir(SOURCE, "local-export", capture_id).exists():
        print(f"Unchanged: capture {capture_id} already holds this export. Nothing written.")
        return
    rows = []
    for line, row in enumerate(legacy_rows, start=2):
        minutes = decimal_or_blank(row.get("time_per_task_minutes"), f"line {line} time_per_task_minutes")
        seconds = format(Decimal(minutes) * 60, "f") if minutes else ""
        effort = (row.get("reasoning_effort") or "").strip()
        rows.append(observation(
            source=SOURCE, dataset="local-export", view="intelligence-index", capture_id=capture_id,
            captured_at=captured_at, snapshot_date=captured_at[:10], source_url=row.get("source_url") or source_url,
            benchmark=INDEX, benchmark_version=row.get("intelligence_index_version", ""),
            model_id=row.get("model", ""), model_name=row["display_name"], provider=row.get("model_developer", ""),
            effort=effort, effort_source="export" if effort else "",
            quality_metric="intelligence_index",
            quality_value=decimal_or_blank(row.get("intelligence_index"), f"line {line}"), quality_scale="0-100",
            cost_usd_per_task=decimal_or_blank(row.get("cost_per_task_usd"), f"line {line}"),
            cost_basis="intelligence_index_task_total",
            duration_seconds_per_task=seconds, duration_basis="estimated_benchmark_task",
            duration_raw=f"{minutes} min" if minutes else "", duration_precision="export",
            source_row_ref=f"{path.name}#{line}",
        ))
    with StagedCapture(archive, SOURCE, "local-export", capture_id) as stage:
        stage.write_bytes(path.name if path.suffix == ".csv" else "export.csv", data)
        stage.write_observations(rows)
        final = stage.publish({
            "source": SOURCE, "dataset": "local-export", "capture_id": capture_id, "captured_at": captured_at,
            "source_url": source_url, "input_sha256": sha256_bytes(data), "row_count": len(rows),
            "timing": "from this authorized export only",
        })
    report_publish(final, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tier", choices=sorted(ENDPOINTS), help="API tier to capture.")
    mode.add_argument("--check", choices=sorted(ENDPOINTS), metavar="TIER", help="Probe one page, write nothing.")
    mode.add_argument("--import-export", type=Path, metavar="CSV", help="Authorized local export CSV.")
    parser.add_argument("--fixture-dir", type=Path,
                        help="Read page-001.json... from here instead of the API. "
                             "Publishes to the separate language-models-<tier>-fixture dataset.")
    parser.add_argument("--capture-id", help="Override the capture id (default: UTC timestamp).")
    parser.add_argument("--captured-at", help="ISO timestamp for --import-export (required there).")
    parser.add_argument("--source-url", default="", help="Source URL recorded for --import-export.")
    parser.add_argument("--repo", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()
    archive = Archive(args.repo)

    try:
        if args.import_export:
            if not args.captured_at:
                raise CollectionError("--import-export needs --captured-at")
            import_export(archive, args.import_export, args.captured_at, args.source_url)
            return
        tier = args.tier or args.check
        if args.fixture_dir:
            origin = f"fixture:{args.fixture_dir.name}"
            def next_page(number):
                path = args.fixture_dir / f"page-{number:03d}.json"
                return path.read_bytes() if path.is_file() else None
        else:
            key = os.environ.get("AA_API_KEY", "").strip()
            if not key:
                raise CollectionError("AA_API_KEY is not set; no request was made")
            origin = ENDPOINTS[tier]
            def next_page(number):
                return fetch_page(f"{ENDPOINTS[tier]}?page={number}", key)[0]
        if args.check:
            if args.fixture_dir:
                data, headers = next_page(1), {}
            else:
                data, headers = fetch_page(f"{ENDPOINTS[tier]}?page=1", key)
            if data is None:
                raise CollectionError("page 1 is missing")
            payload, items, has_more = parse_page(data, 1, "page 1", tier)
            timing = sum(1 for item in items if isinstance(item, dict)
                         and (item.get("performance_v3") or {}).get("time_per_task_seconds") is not None)
            print(f"endpoint={tier} account_tier={payload['tier']} "
                  f"total_pages={payload['pagination']['total_pages']} models_on_page_1={len(items)} has_more={has_more} "
                  f"index_version={payload.get('intelligence_index_version')} rows_with_time_per_task={timing}")
            for name in QUOTA_HEADERS:
                if name in headers:
                    print(f"{name}: {headers[name]}")
            return
        capture_id = args.capture_id or utc_now().replace("-", "").replace(":", "")
        publish_pages(archive, read_pages(next_page, tier), tier, capture_id, origin, fixture=bool(args.fixture_dir))
    except (CollectionError, OSError, csv.Error, json.JSONDecodeError, ValueError) as error:
        parser.exit(1, f"error: {error}\nPrevious complete captures were left in place.\n")


if __name__ == "__main__":
    sys.exit(main())

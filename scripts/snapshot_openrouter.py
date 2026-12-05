#!/usr/bin/env python3
"""Save listed OpenRouter endpoint prices to a dated CSV snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen
from zoneinfo import ZoneInfo


SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data/snapshots/openrouter"
CATALOG_URL = "https://openrouter.ai/api/v1/models"
BENCHMARK_MODELS = {
    "deepseek/deepseek-v4.1-flash-1017": ("DeepSeek V4.1 Flash 1017", "deepseek-v4-1-flash-1017"),
    "google/gemma-4-26b-a4b-it": ("Gemma 4 26B A4B", "gemma-4-26b-a4b"),
    "mistralai/mistral-small-2603": ("Mistral Small 4", "mistral-small-4"),
    "openai/gpt-oss-120b": ("gpt-oss-120b", "gpt-oss-120b"),
    "qwen/qwen3.5-397b-a17b": ("Qwen3.5 397B A17B", "qwen3-5-397b-a17b"),
}


def fetch_data(url: str):
    with urlopen(url, timeout=15) as response:
        return json.load(response)["data"]


def select_routes(models: list[dict], requested: list[str]) -> list[dict]:
    catalog = {model["id"]: model for model in models}
    missing = sorted(set(requested) - catalog.keys())
    if missing:
        raise ValueError(f"Model IDs missing from OpenRouter's catalog: {', '.join(missing)}")
    base_ids = {model_id for model_id in requested if ":" not in model_id}
    return [
        model for model_id, model in sorted(catalog.items())
        if model_id in requested or model_id.partition(":")[0] in base_ids
    ]


def fetch_endpoints(model: dict) -> tuple[str, list[dict]]:
    model_id = model["id"]
    author, slug = model_id.split("/", 1)
    source_url = f"{CATALOG_URL}/{quote(author, safe='')}/{quote(slug, safe=':')}/endpoints"
    route = fetch_data(source_url)
    if route["id"] != model_id or not route["endpoints"]:
        raise ValueError(f"OpenRouter returned missing or mismatched endpoints for {model_id}")
    endpoints = sorted(route["endpoints"], key=lambda item: (item["provider_name"], item["tag"], item["name"]))
    return source_url, endpoints


def per_million(value: str | None) -> str:
    if value is None:
        return ""
    price = Decimal(value)
    if not price.is_finite() or price < 0:
        raise ValueError(f"Invalid token price: {value!r}")
    return format((price * 1_000_000).normalize(), "f")


def endpoint_row(model: dict, endpoint: dict, source_url: str, captured_at: str) -> dict:
    model_id = model["id"]
    base_id, _, variant = model_id.partition(":")
    label, benchmark_slug = BENCHMARK_MODELS.get(base_id, (model["name"], ""))
    benchmark_url = f"https://artificialanalysis.ai/models/{benchmark_slug}" if benchmark_slug else ""
    pricing = endpoint["pricing"]
    input_price = per_million(pricing["prompt"])
    output_price = per_million(pricing["completion"])
    discount = Decimal(str(pricing.get("discount", 0)))
    if not discount.is_finite() or not 0 <= discount <= 1:
        raise ValueError(f"Invalid discount for {model_id}: {discount}")
    overrides = pricing.get("overrides")

    return {
        "captured_at": captured_at,
        "source_url": source_url,
        "model": label,
        "artificial_analysis_model_url": benchmark_url,
        "openrouter_model_id": model_id,
        "route_variant": variant or "standard",
        "provider": endpoint["provider_name"],
        "endpoint_tag": endpoint["tag"],
        "endpoint_name": endpoint["name"],
        "service_tier": endpoint.get("service_tier") or "",
        "quantization": endpoint.get("quantization") or "",
        "context_window_tokens": endpoint.get("context_length") or "",
        "endpoint_status_code": endpoint["status"],
        "zero_token_price": "true" if input_price == output_price == "0" else "false",
        "listed_input_usd_per_million_tokens": input_price,
        "listed_output_usd_per_million_tokens": output_price,
        "listed_cache_read_usd_per_million_tokens": per_million(pricing.get("input_cache_read")),
        "listed_cache_write_usd_per_million_tokens": per_million(pricing.get("input_cache_write")),
        "discount_fraction": str(discount),
        "price_overrides_usd_per_token_json": json.dumps(overrides, separators=(",", ":")) if overrides else "",
    }


def write_snapshot(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", metavar="ID", help="OpenRouter model ID. Repeat for multiple IDs. A base ID includes its listed variants.")
    parser.add_argument("--output", type=Path, help="New output path. Defaults to a dated CSV under data/snapshots/openrouter/.")
    args = parser.parse_args(argv)
    requested = args.model or list(BENCHMARK_MODELS)

    try:
        captured_at = datetime.now(ZoneInfo("Asia/Manila"))
        output = args.output or SNAPSHOT_DIR / f"{captured_at.date()}-model-prices.csv"
        if output.exists():
            raise FileExistsError(f"Snapshot already exists: {output}")
        models = select_routes(fetch_data(CATALOG_URL), requested)
        with ThreadPoolExecutor(max_workers=5) as pool:
            routes = list(pool.map(fetch_endpoints, models))
        timestamp = captured_at.isoformat(timespec="seconds")
        rows = [
            endpoint_row(model, endpoint, source_url, timestamp)
            for model, (source_url, endpoints) in zip(models, routes)
            for endpoint in endpoints
        ]
        write_snapshot(output, rows)
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Saved {len(rows)} endpoints across {len(models)} OpenRouter IDs to {output}.")


if __name__ == "__main__":
    main()

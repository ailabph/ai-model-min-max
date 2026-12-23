#!/usr/bin/env python3
"""Evaluate a preregistered two-configuration pilot from local attempt logs.

Pairs are fixed by ticket and independent run number. Each run continues until
acceptance or the planned attempt limit. Total spend and time include failed
runs and retries. The report is stored in the private archive.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
import io
import json
from pathlib import Path

from collection_common import Archive, CollectionError, ROOT, StagedCapture, decimal_or_blank, read_capture, sha256_bytes, utc_now


SOURCE = "pilot"
METRICS = ("acceptance_rate", "cost_per_accepted", "seconds_per_accepted")
ATTEMPT_COLUMNS = {"ticket", "run", "configuration", "attempt", "accepted", "elapsed_seconds", "cost_usd"}
RunKey = tuple[str, int, str]


@dataclass(frozen=True)
class PilotPlan:
    role: str
    configurations: tuple[str, str]
    tickets: tuple[str, ...]
    runs_per_ticket: int
    max_attempts: int
    minimum_acceptance_rate: Decimal
    margins: dict[str, Decimal]
    public_order: tuple[str, ...]


@dataclass(frozen=True)
class Attempt:
    accepted: bool
    elapsed_seconds: Decimal
    cost_usd: Decimal


def text(value: object, description: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CollectionError(f"{description} must be nonempty text")
    return value.strip()


def number(value: object, description: str, maximum: Decimal | None = None) -> Decimal:
    raw = decimal_or_blank(value, description)
    if raw == "":
        raise CollectionError(f"{description} is required")
    parsed = Decimal(raw)
    if maximum is not None and parsed > maximum:
        raise CollectionError(f"{description} must be at most {maximum}")
    return parsed


def positive_integer(value: object, description: str) -> int:
    if type(value) is not int or value < 1:
        raise CollectionError(f"{description} must be a positive integer")
    return value


def read_plan(data: object) -> PilotPlan:
    if not isinstance(data, dict):
        raise CollectionError("Expected a pilot plan JSON object")
    role = text(data.get("role"), "role")
    text(data.get("harness"), "harness")
    text(data.get("tool_policy"), "tool_policy")
    entries = data.get("configurations")
    if not isinstance(entries, list) or len(entries) != 2:
        raise CollectionError("Plan must list two configurations")
    first, second = (text(entry, "configuration") for entry in entries)
    if first == second:
        raise CollectionError("Plan configurations must be distinct")

    tickets = data.get("tickets")
    if not isinstance(tickets, list) or not tickets:
        raise CollectionError("Plan must list at least one ticket")
    ticket_ids = []
    for ticket in tickets:
        if not isinstance(ticket, dict):
            raise CollectionError("Each ticket must be an object")
        ticket_id = text(ticket.get("id"), "ticket ID")
        text(ticket.get("starting_commit"), f"{ticket_id} starting_commit")
        checks = ticket.get("acceptance_checks")
        if not isinstance(checks, list) or not checks:
            raise CollectionError(f"{ticket_id} must list acceptance checks")
        for check in checks:
            text(check, f"{ticket_id} acceptance check")
        ticket_ids.append(ticket_id)
    if len(set(ticket_ids)) != len(ticket_ids):
        raise CollectionError("Plan ticket IDs must be distinct")

    margins = data.get("margins")
    if not isinstance(margins, dict) or set(margins) != set(METRICS):
        raise CollectionError(f"Plan must specify margins for {', '.join(METRICS)}")
    threshold = number(data.get("minimum_acceptance_rate"), "minimum_acceptance_rate", Decimal(1))
    parsed_margins = {name: number(margins[name], name, Decimal(1) if name == "acceptance_rate" else None)
                      for name in METRICS}
    public_order = data.get("public_order", [])
    if public_order and public_order not in ([first, second], [second, first]):
        raise CollectionError("public_order must list both configurations in benchmark order")
    if not isinstance(public_order, list):
        raise CollectionError("public_order must be a list")
    return PilotPlan(role, (first, second), tuple(ticket_ids),
                     positive_integer(data.get("runs_per_ticket"), "runs_per_ticket"),
                     positive_integer(data.get("max_attempts"), "max_attempts"),
                     threshold, parsed_margins, tuple(public_order))


def index_number(value: str, description: str, maximum: int) -> int:
    if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= maximum:
        raise CollectionError(f"{description} must be between 1 and {maximum}")
    return int(value)


def read_attempts(file, plan: PilotPlan) -> dict[RunKey, tuple[Attempt, ...]]:
    reader = csv.DictReader(file, strict=True)
    headers = reader.fieldnames or []
    if not ATTEMPT_COLUMNS.issubset(headers) or len(set(headers)) != len(headers):
        raise CollectionError(f"Attempt log needs unique columns for {', '.join(sorted(ATTEMPT_COLUMNS))}")

    runs: dict[RunKey, dict[int, Attempt]] = {}
    for row in reader:
        where = f"line {reader.line_num}"
        if None in row or None in row.values():
            raise CollectionError(f"{where}: row width differs from the header")
        ticket, configuration = row["ticket"].strip(), row["configuration"].strip()
        if ticket not in plan.tickets or configuration not in plan.configurations:
            raise CollectionError(f"{where}: ticket or configuration is outside the plan")
        run = index_number(row["run"].strip(), f"{where} run", plan.runs_per_ticket)
        attempt = index_number(row["attempt"].strip(), f"{where} attempt", plan.max_attempts)
        accepted = row["accepted"].strip().casefold()
        if accepted not in {"true", "false"}:
            raise CollectionError(f"{where}: accepted must be true or false")
        entries = runs.setdefault((ticket, run, configuration), {})
        if attempt in entries:
            raise CollectionError(f"{where}: Duplicate attempt for {ticket}/{run}/{configuration}")
        seconds = number(row["elapsed_seconds"], f"{where} elapsed_seconds")
        cost = number(row["cost_usd"], f"{where} cost_usd")
        entries[attempt] = Attempt(accepted == "true", seconds, cost)

    ordered = {}
    for ticket in plan.tickets:
        for run in range(1, plan.runs_per_ticket + 1):
            for configuration in plan.configurations:
                key = (ticket, run, configuration)
                entries = runs.get(key)
                if not entries:
                    raise CollectionError(f"Missing paired run for {ticket}/{run}/{configuration}")
                if sorted(entries) != list(range(1, len(entries) + 1)):
                    raise CollectionError(f"Attempts must be consecutive for {ticket}/{run}/{configuration}")
                attempts = tuple(entries[index] for index in range(1, len(entries) + 1))
                if any(attempt.accepted for attempt in attempts[:-1]):
                    raise CollectionError(f"Attempt recorded after acceptance for {ticket}/{run}/{configuration}")
                if not attempts[-1].accepted and len(attempts) < plan.max_attempts:
                    raise CollectionError(f"Run {ticket}/{run}/{configuration} ended before using its retry budget")
                ordered[key] = attempts
    return ordered


def summarize(configuration: str, runs: list[tuple[Attempt, ...]]) -> dict:
    accepted = sum(attempts[-1].accepted for attempts in runs)
    cost = sum((attempt.cost_usd for attempts in runs for attempt in attempts), Decimal(0))
    seconds = sum((attempt.elapsed_seconds for attempts in runs for attempt in attempts), Decimal(0))
    first_accepted = sum(attempts[0].accepted for attempts in runs)
    return {
        "configuration": configuration, "runs": len(runs), "attempts": sum(map(len, runs)),
        "first_attempt_acceptances": first_accepted, "accepted_runs": accepted,
        "first_attempt_acceptance_rate": Decimal(first_accepted) / len(runs),
        "acceptance_rate": Decimal(accepted) / len(runs),
        "total_cost_usd": cost, "total_elapsed_seconds": seconds,
        "cost_per_accepted": cost / accepted if accepted else None,
        "seconds_per_accepted": seconds / accepted if accepted else None,
    }


def choose(plan: PilotPlan, summaries: list[dict]) -> dict:
    eligible = [entry for entry in summaries if entry["acceptance_rate"] >= plan.minimum_acceptance_rate]
    if not eligible:
        return {"status": "no_eligible_configuration", "winner": None, "metric": "minimum_acceptance_rate"}
    if len(eligible) == 1:
        return {"status": "preferred", "winner": eligible[0]["configuration"], "metric": "minimum_acceptance_rate"}

    first, second = eligible
    for metric in METRICS:
        left, right = first[metric], second[metric]
        if left is None or right is None or abs(left - right) <= plan.margins[metric]:
            continue
        first_wins = left > right if metric == "acceptance_rate" else left < right
        winner = first if first_wins else second
        return {"status": "preferred", "winner": winner["configuration"], "metric": metric}
    return {"status": "inconclusive", "winner": None, "metric": None}


def evaluate(plan: PilotPlan, runs: dict[RunKey, tuple[Attempt, ...]]) -> dict:
    first, second = plan.configurations
    pairs = []
    outcomes = {"both_accepted": 0, "a_only": 0, "b_only": 0, "neither_accepted": 0}
    labels = {(True, True): "both_accepted", (True, False): "a_only",
              (False, True): "b_only", (False, False): "neither_accepted"}
    for ticket in plan.tickets:
        for run in range(1, plan.runs_per_ticket + 1):
            a, b = (runs[(ticket, run, configuration)][-1].accepted for configuration in (first, second))
            outcome = labels[a, b]
            outcomes[outcome] += 1
            pairs.append({"ticket": ticket, "run": run, "accepted": {first: a, second: b}, "outcome": outcome})

    summaries = [summarize(configuration, [attempts for key, attempts in runs.items() if key[2] == configuration])
                 for configuration in plan.configurations]
    decision = choose(plan, summaries)
    preference = plan.public_order[0] if plan.public_order else None
    return {
        "role": plan.role, "ticket_count": len(plan.tickets), "runs_per_ticket": plan.runs_per_ticket,
        "paired_run_count": len(pairs), "configurations": summaries, "paired_outcomes": outcomes,
        "pairs": pairs, "decision": decision,
        "public_comparison": {"public_preference": preference,
                              "agreement": preference == decision["winner"] if preference and decision["winner"] else None},
    }


def save_report(archive: Archive, plan_file: Path, attempts_file: Path) -> tuple[Path, str]:
    plan_bytes, attempts_bytes = plan_file.read_bytes(), attempts_file.read_bytes()
    plan = read_plan(json.loads(plan_bytes, parse_float=Decimal))
    attempts = read_attempts(io.StringIO(attempts_bytes.decode("utf-8-sig"), newline=""), plan)
    report = evaluate(plan, attempts)
    source_hashes = {"plan_sha256": sha256_bytes(plan_bytes), "attempts_sha256": sha256_bytes(attempts_bytes)}
    report.update(source_hashes)
    capture_id = sha256_bytes(json.dumps(source_hashes, sort_keys=True).encode())[:16]
    output = archive.capture_dir(SOURCE, plan.role, capture_id)
    if output.exists() and (output / "capture.json").is_file():
        metadata = read_capture(output)
        if all(metadata.get(name) == value for name, value in source_hashes.items()):
            return output, "Unchanged"
    with StagedCapture(archive, SOURCE, plan.role, capture_id) as capture:
        capture.write_bytes("plan.json", plan_bytes)
        capture.write_bytes("attempts.csv", attempts_bytes)
        capture.write_text("report.json", json.dumps(report, default=str, indent=2) + "\n")
        capture.publish({"source": SOURCE, "dataset": plan.role, "capture_id": capture_id,
                         "captured_at": utc_now(), "paired_run_count": report["paired_run_count"], **source_hashes})
    return output, "Saved"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Preregistered paired-trial JSON plan.")
    parser.add_argument("--attempts", type=Path, required=True, help="Local per-attempt CSV log.")
    parser.add_argument("--repo", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        path, status = save_report(Archive(args.repo), args.plan, args.attempts)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"{status}: {path / 'report.json'}")


if __name__ == "__main__":
    main()

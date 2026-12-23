#!/usr/bin/env python3
"""Build the min-max canvas from ranked CSVs, the raw model CSV, and local notes.

    python3 scripts/build_minmax_canvas.py \\
      --tiers results/YYYY-MM-DD \\
      --models results/collections/artificial-analysis/html-snapshot/YYYY-MM-DD-models-raw.csv \\
      --notes results/YYYY-MM-DD/canvas-notes.json \\
      --output .agents/canvas/canvas.html

--tiers   Directory holding frontier.csv and budget.csv.
--models  Raw Artificial Analysis CSV. Role picks are computed from it.
--notes   Written takeaways and advice. Start one with --new-notes PATH.
--roles   Role tests, weights, and gate. Defaults to templates/minmax-roles.json.

Layout lives in templates/minmax-canvas.html. The build fails when a note is missing
or still says TODO, and when the output is not Git-ignored.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates/minmax-canvas.html"
ROLES = ROOT / "templates/minmax-roles.json"
MARKER = "__CANVAS_DATA__"
COST, SECONDS = "intelligenceIndexCostPerTask", "intelligenceIndexTimePerTask"
# id, label, cost unit, speed unit, seconds per displayed unit (None: throughput)
BENCHMARKS = (
    ("intelligence_index", "Artificial Analysis", "USD/task", "Min/task", 60),
    ("vals_index", "Vals Index", "USD/test", "Min/test", 60),
    ("gpqa_diamond", "GPQA Diamond", "USD/task", "Sec/task", 1),
    ("tau_bench_verified_airline", "τ²-Bench Airline", "USD/task", "Sec/task", 1),
    ("llm_stats_score", "LLM Stats", "USD/1M tok", "Char/s", None),
)
TODO = "TODO"
NOTES = {
    "title": TODO,
    "takeaways": {view: {"headline": TODO, "text": TODO} for view in ("frontier", "budget", "roles")},
    "benchmarks": {bench[0]: TODO for bench in BENCHMARKS},
    "budget_uses": [{"label": TODO, "text": TODO}],
    "budget_care": [{"label": TODO, "text": TODO}],
    "role_notes": [TODO],
    "documents": [{"work": TODO, "pick": TODO, "why": TODO, "input_cost": TODO}],
    "document_steps": [TODO],
    "limits": [TODO],
    "warnings": [TODO],
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def note_problems(value, shape=NOTES, where="notes"):
    if isinstance(shape, dict):
        if not isinstance(value, dict):
            return [f"{where}: expected an object"]
        return [problem for key, inner in shape.items() for problem in (
            note_problems(value[key], inner, f"{where}.{key}") if key in value else [f"{where}.{key}: missing"])]
    if isinstance(shape, list):
        if not isinstance(value, list) or not value:
            return [f"{where}: expected a nonempty list"]
        return [problem for i, item in enumerate(value) for problem in note_problems(item, shape[0], f"{where}[{i}]")]
    if not isinstance(value, str) or not value.strip() or value.strip() == TODO:
        return [f"{where}: write this note"]
    return []


def short_name(row):
    return row["model"].split(": ", 1)[-1].replace(", Default Fallback", "")


def release_name(row):
    return re.sub(r" (Minimal|Low|Medium|High|Xhigh|Max)$", "", short_name(row))


def tier_view(rows, tier, bench):
    bench_id, _, _, _, seconds = bench
    members = sorted((row for row in rows if row["benchmark"] == bench_id), key=lambda row: int(row[f"{tier}_rank"]))
    if not members:
        return None
    first = members[0]
    scale = 100 if first["quality_scale"] == "0-1" else 1
    unit = "%" if first["quality_scale"] else ""
    seen, out = set(), []
    for row in members:
        identity = (row["model_id"], row["effort"])
        if identity in seen:
            continue
        seen.add(identity)
        speed = float(row["duration_seconds_per_task"]) / seconds if seconds else float(row["output_chars_per_second"])
        out.append({
            "rank": int(row[f"{tier}_rank"]), "model": short_name(row), "route": row["provider"],
            "quality": float(row["quality_value"]) * scale, "speed": speed,
            "cost": float(row["cost_usd_per_task"] if seconds else row["blended_usd_per_million_tokens"]),
            "score": float(row[f"{tier}_minmax_score"]),
            "samples": int(float(row["sample_count"])) if row["sample_count"] else None,
        })
    floor = f"Quality {float(first[f'{tier}_quality_floor']) * scale:.1f}{unit} or higher"
    if tier == "frontier":
        gate = f"{floor}. No cost limit."
    else:
        anchor = first["budget_anchor_model"].split(": ", 1)[-1]
        gate = f"{floor}, cost ${float(first['budget_cost_ceiling']):.4g} or less. Baseline: {anchor}."
    return {"rows": out, "gate": gate, "total": len(members)}


def on_both(rows, tier):
    best = {}
    for bench in ("intelligence_index", "vals_index"):
        members = sorted((row for row in rows if row["benchmark"] == bench), key=lambda row: -int(row[f"{tier}_rank"]))
        best[bench] = {release_name(row): row for row in members}
    aa, vals = best["intelligence_index"], best["vals_index"]
    out = [{
        "model": name, "setting": aa[name]["effort"],
        "aa_rank": int(aa[name][f"{tier}_rank"]), "aa_quality": float(aa[name]["quality_value"]),
        "aa_cost": float(aa[name]["cost_usd_per_task"]),
        "vals_rank": int(vals[name][f"{tier}_rank"]), "vals_quality": float(vals[name]["quality_value"]),
        "vals_cost": float(vals[name]["cost_usd_per_task"]),
    } for name in aa.keys() & vals.keys()]
    return sorted(out, key=lambda row: (row["aa_rank"] + row["vals_rank"], row["model"]))


def scaled(value, values):
    low, high = min(values), max(values)
    return (value - low) / (high - low) if high > low else 0.5


def rank_role(models, role, gate, cost_cap=None):
    """Average the rescaled role tests, drop rows under the gate, then min-max the rest."""
    needed = [*role["tests"], COST, SECONDS, "intelligenceIndex"]
    missing = [column for column in needed if models and column not in models[0]]
    if missing:
        raise ValueError(f"{role['label']}: columns not in the model CSV: {', '.join(missing)}")
    pool = [row for row in models if row["isReasoning"] == "true" and all(row[column] for column in needed)
            and (cost_cap is None or float(row[COST]) <= cost_cap)]
    if not pool:
        return []
    columns = {test: [float(row[test]) for row in pool] for test in role["tests"]}
    quality = [sum(scaled(float(row[test]), columns[test]) for test in columns) / len(columns) for row in pool]
    kept = [(row, value) for row, value in zip(pool, quality) if value >= gate * max(quality)]
    qualities = [value for _, value in kept]
    costs, times = [float(row[COST]) for row, _ in kept], [float(row[SECONDS]) for row, _ in kept]
    weights = role["weights"]
    out = [{
        "model": f"{row['release_name']} {row['suffix']}".strip().replace(", Default Fallback", ""),
        "maker": row["modelCreatorName"], "cost": float(row[COST]), "minutes": float(row[SECONDS]) / 60,
        "score": 100 * (weights["quality"] * scaled(value, qualities)
                        + weights["speed"] * (1 - scaled(float(row[SECONDS]), times))
                        + weights["cost"] * (1 - scaled(float(row[COST]), costs))) / sum(weights.values()),
    } for row, value in kept]
    return sorted(out, key=lambda row: (-row["score"], row["cost"], row["model"]))


def role_views(models, config, tier_cap):
    cap = tier_cap if config["budget_cost_cap"] == "tier" else config["budget_cost_cap"]
    views = []
    for role in config["roles"]:
        ranked = rank_role(models, role, config["quality_gate"])
        if not ranked:
            raise ValueError(f"{role['label']}: no model has every required value")
        cheap = rank_role(models, role, config["quality_gate"], cap) if cap is not None else []
        views.append({
            "label": role["label"], "judged_on": role["judged_on"], "best": ranked[0],
            "other_maker": next((row for row in ranked if row["maker"] != ranked[0]["maker"]), None),
            "budget": cheap[0] if cheap else None,
        })
    return views, cap


def role_method(config, cap):
    weights = [role["weights"] for role in config["roles"]]
    if all(len(set(weight.values())) == 1 for weight in weights):
        mix = "Then quality, speed and cost count one third each."
    else:
        mix = "Then quality, speed and cost are weighted: " + "; ".join(
            "{} {:.0f}/{:.0f}/{:.0f}".format(role["label"], *(100 * role["weights"][key] / sum(role["weights"].values())
                                                             for key in ("quality", "speed", "cost")))
            for role in config["roles"]) + "."
    budget = f" Budget picks use the same rule among models at ${cap:.2f} per task or less." if cap is not None else ""
    return ("Role quality is the average of the listed benchmark scores, each rescaled from 0 to 1. A model needs at least "
            f"{config['quality_gate']:.0%} of the best role quality to qualify. {mix}{budget}")


def build_data(tiers, models, notes, config):
    problems = note_problems(notes)
    if problems:
        raise ValueError("Finish the notes first:\n  " + "\n  ".join(problems))
    aa = next((row for row in tiers["budget"] if row["benchmark"] == "intelligence_index"), None)
    roles, cap = role_views(models, config, float(aa["budget_cost_ceiling"]) if aa else None)
    benchmarks = []
    for bench in BENCHMARKS:
        members = [row for rows in tiers.values() for row in rows if row["benchmark"] == bench[0]]
        benchmarks.append({
            "id": bench[0], "label": bench[1], "cost_unit": bench[2], "speed_unit": bench[3],
            "higher_speed_better": bench[4] is None, "percent": bool(members and members[0]["quality_scale"]),
            "tiers": {tier: tier_view(rows, tier, bench) for tier, rows in tiers.items()},
        })
    return {
        "captured": models[0]["captured_at"][:10], "notes": notes, "benchmarks": benchmarks,
        "both": {tier: on_both(rows, tier) for tier, rows in tiers.items()},
        "roles": roles, "role_method": role_method(config, cap),
    }


def render(template, data):
    if template.count(MARKER) != 1:
        raise ValueError(f"The template must hold {MARKER} exactly once")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.replace(MARKER, payload)


def write_private(path, text):
    target = path.resolve()
    if target.is_relative_to(ROOT) and subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "-q", "--", str(target)], check=False).returncode:
        raise ValueError(f"Output must be Git-ignored: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(prefix=".canvas-", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiers", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--roles", type=Path, default=ROLES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--new-notes", type=Path, metavar="PATH", help="Write a blank notes file and exit.")
    args = parser.parse_args()
    try:
        if args.new_notes:
            if args.new_notes.exists():
                raise ValueError(f"Already exists: {args.new_notes}")
            write_private(args.new_notes, json.dumps(NOTES, indent=2, ensure_ascii=False) + "\n")
            print(f"Wrote {args.new_notes}. Replace every {TODO}.")
            return
        if not all((args.tiers, args.models, args.notes, args.output)):
            parser.error("--tiers, --models, --notes, and --output are required")
        tiers = {tier: read_csv(args.tiers / f"{tier}.csv") for tier in ("frontier", "budget")}
        data = build_data(tiers, read_csv(args.models), json.loads(args.notes.read_text(encoding="utf-8")),
                          json.loads(args.roles.read_text(encoding="utf-8")))
        write_private(args.output, render(TEMPLATE.read_text(encoding="utf-8"), data))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote {args.output}.")
    for role in data["roles"]:
        print(f"  {role['label']}: {role['best']['model']} ({role['best']['score']:.1f})")


if __name__ == "__main__":
    main()

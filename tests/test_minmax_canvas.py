import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_minmax_canvas as canvas


def model(name, test, cost, seconds, maker="A"):
    return {"captured_at": "2030-01-02T00:00:00+00:00", "release_name": name, "suffix": "High", "modelCreatorName": maker,
            "isReasoning": "true", "intelligenceIndex": "50", "t": str(test), canvas.COST: str(cost), canvas.SECONDS: str(seconds)}


def tier_row(tier, bench, name, rank=1, provider=""):
    return {"benchmark": bench, "model": f"Maker: {name} High", "model_id": name, "effort": "high", "provider": provider,
            "quality_scale": "" if bench == "intelligence_index" else "0-100", "quality_value": "60", "sample_count": "",
            "duration_seconds_per_task": "120", "output_chars_per_second": "", "cost_usd_per_task": "1",
            "blended_usd_per_million_tokens": "", f"{tier}_rank": str(rank), f"{tier}_minmax_score": "50",
            f"{tier}_quality_floor": "54", "budget_anchor_model": "Base", "budget_cost_ceiling": "2"}


def filled(shape):
    if isinstance(shape, dict):
        return {key: filled(value) for key, value in shape.items()}
    return [filled(shape[0])] if isinstance(shape, list) else "</script><b>note"


ROLE = {"label": "R", "judged_on": "t", "tests": ["t"], "weights": {"quality": 1, "speed": 1, "cost": 1}}
CONFIG = {"quality_gate": 0.9, "budget_cost_cap": "tier", "roles": [ROLE]}


class RoleTests(unittest.TestCase):
    def test_gate_drops_weak_models_before_scaling(self):
        models = [model("Top", 100, 10, 100), model("Near", 95, 5, 50), model("Weak", 0, 0.1, 1)]
        ranked = canvas.rank_role(models, ROLE, 0.9)
        self.assertEqual([row["model"] for row in ranked], ["Near High", "Top High"])
        self.assertAlmostEqual(ranked[0]["score"], 200 / 3)

    def test_weights_change_the_winner(self):
        models = [model("Top", 100, 10, 100), model("Near", 95, 5, 50), model("Weak", 0, 0.1, 1)]
        role = {**ROLE, "weights": {"quality": 8, "speed": 1, "cost": 1}}
        self.assertEqual(canvas.rank_role(models, role, 0.9)[0]["model"], "Top High")

    def test_cost_cap_and_missing_values(self):
        models = [model("Top", 100, 10, 100), model("Cheap", 40, 1, 50), model("Blank", "", 1, 50)]
        self.assertEqual([row["model"] for row in canvas.rank_role(models, ROLE, 0.9, 2)], ["Cheap High"])

    def test_renamed_benchmark_is_reported(self):
        with self.assertRaisesRegex(ValueError, "gone"):
            canvas.rank_role([model("Top", 1, 1, 1)], {**ROLE, "tests": ["gone"]}, 0.9)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tiers = {tier: [tier_row(tier, "intelligence_index", "M"), tier_row(tier, "vals_index", "M")]
                      for tier in ("frontier", "budget")}
        self.models = [model("Top", 100, 10, 100), model("Other", 95, 1, 50, "B"), model("Weak", 0, 1, 50)]

    def test_blank_notes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "notes.takeaways.budget.text"):
            canvas.build_data(self.tiers, self.models, copy.deepcopy(canvas.NOTES), CONFIG)

    def test_render_round_trips_and_escapes_script_end(self):
        data = canvas.build_data(self.tiers, self.models, filled(canvas.NOTES), CONFIG)
        page = canvas.render(canvas.TEMPLATE.read_text(encoding="utf-8"), data)
        payload = page.split('id="data">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload), data)
        self.assertEqual(data["both"]["frontier"][0]["model"], "M")
        self.assertEqual(data["roles"][0]["other_maker"]["maker"], "A")
        self.assertIsNone(data["benchmarks"][2]["tiers"]["budget"])

    def test_routes_collapse_but_total_counts_them(self):
        rows = [tier_row("frontier", "vals_index", "M", 2, "slow"), tier_row("frontier", "vals_index", "M", 1, "fast")]
        view = canvas.tier_view(rows, "frontier", canvas.BENCHMARKS[1])
        self.assertEqual((view["total"], [row["route"] for row in view["rows"]]), (2, ["fast"]))

    def test_tracked_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Git-ignored"):
            canvas.write_private(canvas.ROOT / "scripts/canvas.html", "x")


if __name__ == "__main__":
    unittest.main()

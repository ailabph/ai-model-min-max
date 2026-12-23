"""Regression cases for paired trial decisions and retry accounting."""

from decimal import Decimal
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from collection_common import CollectionError
from score_pilot import evaluate, read_attempts, read_plan


PLAN = {
    "role": "coder",
    "configurations": ["a", "b"],
    "harness": "test-harness",
    "tool_policy": "same-tools",
    "tickets": [
        {"id": "one", "starting_commit": "commit-1", "acceptance_checks": ["first check"]},
        {"id": "two", "starting_commit": "commit-2", "acceptance_checks": ["second check"]},
    ],
    "runs_per_ticket": 1,
    "max_attempts": 2,
    "minimum_acceptance_rate": "0.5",
    "margins": {"acceptance_rate": "0", "cost_per_accepted": "0.1", "seconds_per_accepted": "1"},
    "public_order": ["a", "b"],
}
HEADER = "ticket,run,configuration,attempt,accepted,elapsed_seconds,cost_usd\n"
ROWS = (
    "one,1,a,1,false,20,1\n"
    "one,1,a,2,true,10,2\n"
    "two,1,a,1,false,20,1\n"
    "two,1,a,2,false,10,1\n"
    "one,1,b,1,true,10,1\n"
    "two,1,b,1,false,10,0.5\n"
    "two,1,b,2,false,5,0.5\n"
)


def score(rows=ROWS, **overrides):
    plan = read_plan({**PLAN, **overrides})
    attempts = read_attempts(io.StringIO(HEADER + rows), plan)
    return evaluate(plan, attempts)


class PilotTests(unittest.TestCase):
    def test_counts_failed_and_retried_attempts_in_cost_and_time(self):
        result = score()
        a, b = result["configurations"]
        self.assertEqual((a["accepted_runs"], a["first_attempt_acceptances"], a["attempts"]), (1, 0, 4))
        self.assertEqual(a["cost_per_accepted"], Decimal("5"))
        self.assertEqual(a["seconds_per_accepted"], Decimal("60"))
        self.assertEqual(b["cost_per_accepted"], Decimal("2"))
        self.assertEqual(result["paired_outcomes"], {"both_accepted": 1, "a_only": 0, "b_only": 0, "neither_accepted": 1})
        self.assertEqual(result["decision"]["winner"], "b")
        self.assertEqual(result["decision"]["metric"], "cost_per_accepted")
        self.assertFalse(result["public_comparison"]["agreement"])

    def test_acceptance_floor_precedes_economic_margins(self):
        rows = ROWS.replace("two,1,a,2,false,10,1", "two,1,a,2,true,10,1")
        result = score(rows, minimum_acceptance_rate="0.75")
        self.assertEqual(result["decision"]["winner"], "a")
        self.assertEqual(result["decision"]["metric"], "minimum_acceptance_rate")
        self.assertTrue(result["public_comparison"]["agreement"])

    def test_inside_margins_and_no_accepted_tasks(self):
        margins = {"acceptance_rate": "1", "cost_per_accepted": "100", "seconds_per_accepted": "100"}
        result = score(margins=margins)
        self.assertEqual(result["decision"]["status"], "inconclusive")
        rows = ROWS.replace(",true,", ",false,") + "one,1,b,2,false,0,0\n"
        result = score(rows, minimum_acceptance_rate="0")
        self.assertEqual(result["decision"]["status"], "inconclusive")
        self.assertIsNone(result["configurations"][0]["cost_per_accepted"])

    def test_rejects_incomplete_pairs_and_retry_after_acceptance(self):
        with self.assertRaisesRegex(CollectionError, "Missing paired run"):
            score(ROWS.replace("two,1,b,1,false,10,0.5\n", "").replace("two,1,b,2,false,5,0.5\n", ""))
        with self.assertRaisesRegex(CollectionError, "after acceptance"):
            score(ROWS + "one,1,b,2,false,15,1\n")

    def test_rejects_unaccepted_run_before_retry_budget_is_exhausted(self):
        with self.assertRaisesRegex(CollectionError, "retry budget"):
            score(ROWS.replace("two,1,b,2,false,5,0.5\n", ""))

    def test_rejects_duplicate_attempts_and_numbers_outside_trial(self):
        with self.assertRaisesRegex(CollectionError, "Duplicate attempt"):
            score(ROWS + "one,1,a,1,false,20,1\n")
        with self.assertRaisesRegex(CollectionError, "attempt must be between"):
            score(ROWS + "one,1,a,3,false,20,1\n")
        with self.assertRaisesRegex(CollectionError, "finite"):
            score(ROWS.replace("10,0.5", "10,Infinity"))


if __name__ == "__main__":
    unittest.main()

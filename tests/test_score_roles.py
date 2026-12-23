"""Synthetic tests for scripts/score_roles.py. Run: python3 -m unittest discover -s tests"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import collection_common as common  # noqa: E402
import score_roles as sr  # noqa: E402

OR_GROUP = dict(source="openrouter", dataset="benchmark-leaderboard", view="gpqa", benchmark="gpqa",
                benchmark_version="m1", harness="", quality_metric="accuracy", quality_scale="0-1",
                cost_basis="avg_inference_cost_per_task", duration_basis="model_generation")
VALS_GROUP = dict(source="vals-ai", dataset="vals-index-overall", view="overall", benchmark="vals_index",
                  benchmark_version="v2", harness="", quality_metric="accuracy", quality_scale="0-100",
                  cost_basis="cost_per_test", duration_basis="reported_test_duration")
AA_GROUP = dict(source="artificial-analysis", dataset="language-models-pro", view="intelligence-index",
                benchmark="artificial_analysis_intelligence_index", benchmark_version="4", harness="",
                quality_metric="intelligence_index", quality_scale="0-100",
                cost_basis="intelligence_index_task_total", duration_basis="estimated_benchmark_task")


def row(group, model_id, quality, cost, time, provider="", effort="", capture="c1", **extra):
    return common.observation(**group, capture_id=capture, model_id=model_id, provider=provider, effort=effort,
                              quality_value=quality, cost_usd_per_task=cost, duration_seconds_per_task=time,
                              **extra)


def bench(name, group, floor, weight=1, route_scope="required", **extra):
    return {"name": name, "weight": weight, "quality_floor": floor, "route_scope": route_scope, **group, **extra}


def base_spec(**changes):
    spec = {
        "role": "coder",
        "aliases": {"openrouter:acme/sol-1": "sol", "openrouter:acme/astra-1": "astra",
                    "artificial-analysis:aa-sol-high": "sol", "artificial-analysis:aa-astra-xhigh": "astra",
                    "vals-ai:Acme Sol": "sol"},
        "metric_weights": {"quality": 0.5, "time": 0.2, "cost": 0.3},
        "normalizer": {"cost": {"kind": "linear"}, "time": {"kind": "linear"}},
        "clip_threshold": 0.25,
        "benchmarks": [bench("or-gpqa", OR_GROUP, 0.5), bench("aa-index", AA_GROUP, 40, route_scope="not_applicable")],
        "candidates": [{"id": "sol-high", "model": "sol", "effort": "high", "route": "Acme"},
                       {"id": "astra-xhigh", "model": "astra", "effort": "xhigh", "route": "Acme"}],
    }
    spec.update(changes)
    return spec


def rows_ok():
    return [
        row(OR_GROUP, "acme/sol-1", "0.8", "0.10", "20", provider="Acme", effort="high"),
        row(OR_GROUP, "acme/astra-1", "0.9", "0.30", "40", provider="Acme", effort="xhigh"),
        row(OR_GROUP, "other/cheap", "0.55", "0", "10", provider="Other"),        # genuine zero cost
        row(OR_GROUP, "other/weak", "0.2", "0.01", "5", provider="Other"),        # below floor
        row(AA_GROUP, "aa-sol-high", "60", "1.0", "100", provider="Acme", effort="high", capture="a1"),
        row(AA_GROUP, "aa-astra-xhigh", "70", "2.0", "300", provider="Acme", effort="xhigh", capture="a1"),
        row(AA_GROUP, "aa-other", "50", "0.5", "50", provider="Other", capture="a1"),
    ]


def loaded(spec):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as file:
        json.dump(spec, file)
    try:
        return sr.load_spec(Path(file.name))
    finally:
        Path(file.name).unlink()


class SpecTests(unittest.TestCase):
    def test_rejects_double_counted_benchmark_and_bad_weights(self):
        spec = base_spec()
        spec["benchmarks"].append({**spec["benchmarks"][0], "name": "again"})
        with self.assertRaisesRegex(common.CollectionError, "defined twice"):
            loaded(spec)
        for weights in ({"quality": 1, "time": 0, "cost": 1}, {"quality": 1, "cost": 1}):
            with self.assertRaises(common.CollectionError):
                loaded(base_spec(metric_weights=weights))
        bad = base_spec()
        bad["benchmarks"][0]["weight"] = -1
        with self.assertRaisesRegex(common.CollectionError, "positive"):
            loaded(bad)

    def test_rejects_duplicate_alias_keys_and_candidates(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as file:
            file.write(json.dumps(base_spec()).replace('"aliases": {', '"aliases": {"openrouter:x": "a", "openrouter:x": "b", '))
        with self.assertRaisesRegex(common.CollectionError, "repeats keys"):
            sr.load_spec(Path(file.name))
        Path(file.name).unlink()
        spec = base_spec()
        spec["candidates"].append({**spec["candidates"][0], "id": "copy"})
        with self.assertRaisesRegex(common.CollectionError, "repeats"):
            loaded(spec)

    def test_effort_and_route_scope_must_be_explicit(self):
        spec = base_spec()
        del spec["candidates"][0]["effort"]
        with self.assertRaisesRegex(common.CollectionError, "exact effort"):
            loaded(spec)
        spec = base_spec()
        del spec["benchmarks"][1]["route_scope"]
        with self.assertRaisesRegex(common.CollectionError, "route_scope must be stated"):
            loaded(spec)
        spec = base_spec()
        spec["benchmarks"][0]["requires"] = ["route"]
        with self.assertRaisesRegex(common.CollectionError, "replaced by route_scope"):
            loaded(spec)

    def test_unversioned_benchmark_is_shortlist_only(self):
        local = dict(AA_GROUP, dataset="local-export", benchmark_version="")
        with self.assertRaisesRegex(common.CollectionError, "shortlist_only"):
            loaded(base_spec(benchmarks=[bench("or", OR_GROUP, 0.5), bench("aa-local", local, 40)]))
        spec = loaded(base_spec(benchmarks=[bench("or-gpqa", OR_GROUP, 0.5),
                                            bench("aa-local", local, 40, shortlist_only=True)]))
        rows = rows_ok()[:4] + [row(local, "aa-sol-high", "60", "1", "100", provider="Acme", capture="x1")]
        short = {(r["benchmark_name"], r["release"]) for r in sr.shortlist(spec, rows)}
        self.assertIn(("aa-local", "sol"), short)
        reference = sr.build_reference(spec, rows)
        self.assertEqual(set(reference["benchmarks"]), {"or-gpqa"})
        result = sr.score(spec, reference, rows)
        self.assertEqual({e["benchmark"] for e in result["evidence"]}, {"or-gpqa"})
        only_short = loaded(base_spec(benchmarks=[bench("aa-local", local, 40, shortlist_only=True)]))
        with self.assertRaisesRegex(common.CollectionError, "nothing to reference"):
            sr.build_reference(only_short, rows)

    def test_route_bearing_dataset_must_match_route(self):
        spec = base_spec()
        spec["benchmarks"][0]["route_scope"] = "not_applicable"
        with self.assertRaisesRegex(common.CollectionError, "route_scope must be required"):
            loaded(spec)
        spec["benchmarks"][0]["shortlist_only"] = True       # evidence-only stays allowed
        loaded(spec)

    def test_same_source_benchmark_scored_once(self):
        other_view = dict(OR_GROUP, view="gpqa-alt")
        other_version = dict(OR_GROUP, benchmark_version="m9", dataset="benchmark-runs")
        for group in (other_view, other_version):
            with self.subTest(group), self.assertRaisesRegex(common.CollectionError, "one weight"):
                loaded(base_spec(benchmarks=[bench("a", OR_GROUP, 0.5), bench("b", group, 0.5)]))
        loaded(base_spec(benchmarks=[bench("a", OR_GROUP, 0.5),
                                     bench("b", other_view, 0.5, shortlist_only=True)]))
        # A different source running the same benchmark keeps its own weight.
        loaded(base_spec(benchmarks=[bench("a", OR_GROUP, 0.5),
                                     bench("b", dict(VALS_GROUP, benchmark="gpqa"), 40, route_scope="not_applicable")]))

    def test_log_scale_needs_positive_scale(self):
        with self.assertRaises(common.CollectionError):
            loaded(base_spec(normalizer={"cost": {"kind": "log1p", "scale": 0}}))


class ShortlistTests(unittest.TestCase):
    def test_one_row_per_release_with_gaps_and_no_invented_join(self):
        spec = loaded(base_spec(benchmarks=[bench("vals", VALS_GROUP, 40)]))
        rows = [row(VALS_GROUP, "Acme Sol", "61", "0.4", "2507", capture="v1"),
                row(VALS_GROUP, "Acme Sol Max", "65", "", "3000", capture="v1")]
        out = sr.shortlist(spec, rows)
        by_release = {r["release"]: r for r in out}
        self.assertEqual(set(by_release), {"sol", "vals-ai:Acme Sol Max"})          # no fuzzy alias
        self.assertEqual(by_release["vals-ai:Acme Sol Max"]["alias_status"], "unmapped")
        self.assertEqual(by_release["vals-ai:Acme Sol Max"]["complete"], "no")
        self.assertEqual((by_release["sol"]["release_effort"], by_release["sol"]["route"]), ("unknown", "unknown"))

    def test_mixed_effort_and_fixed_selection_rule(self):
        spec = loaded(base_spec(benchmarks=[bench("or", OR_GROUP, 0.5)]))
        rows = [row(OR_GROUP, "acme/sol-1", "0.99", "", "1", provider="A", effort="low", sample_count="500"),
                row(OR_GROUP, "acme/sol-1", "0.10", "9", "99", provider="B", effort="high", sample_count="100"),
                row(OR_GROUP, "acme/sol-1", "0.50", "1", "10", provider="C", effort="", sample_count="200")]
        pick, = sr.shortlist(spec, rows)
        # Complete coverage first, then larger sample; quality never decides.
        self.assertEqual((pick["provider_field"], pick["release_effort"], pick["rows_for_release"]), ("C", "mixed", "3"))
        self.assertEqual(pick["selected_effort"], "unknown")

    def test_aa_provider_is_not_a_route(self):
        spec = loaded(base_spec(benchmarks=[bench("aa", AA_GROUP, 40)]))
        pick = [r for r in sr.shortlist(spec, rows_ok()) if r["release"] == "sol"][0]
        self.assertEqual((pick["route"], pick["provider_field"]), ("unknown", "Acme"))


class ReferenceAndScoreTests(unittest.TestCase):
    def setUp(self):
        self.spec = loaded(base_spec())
        self.reference = sr.build_reference(self.spec, rows_ok())

    def test_reference_bounds_from_floor_eligible_complete_rows(self):
        or_ref = self.reference["benchmarks"]["or-gpqa"]
        self.assertEqual(or_ref["bounds"]["cost"], [0.0, 0.3])           # genuine zero kept
        self.assertEqual(or_ref["bounds"]["quality"], [0.55, 0.9])       # 0.2 is below the floor
        self.assertEqual(or_ref["full_group_bounds"]["quality"], [0.2, 0.9])
        self.assertEqual(or_ref["rows"], {"group": 4, "complete": 4, "floor_eligible": 3})
        self.assertEqual(or_ref["clip_threshold"], 0.25)

    def test_exact_composite_across_distinct_benchmarks(self):
        result = sr.score(self.spec, self.reference, rows_ok())
        by_id = {c["candidate"]: c for c in result["candidates"]}
        self.assertEqual(by_id["sol-high"]["gaps"], {})
        self.assertEqual(by_id["astra-xhigh"]["gaps"], {})
        self.assertIsNotNone(by_id["sol-high"]["composite"])
        self.assertEqual(sorted(result["order"]), ["astra-xhigh", "sol-high"])
        sol_or = [e for e in result["evidence"] if e["candidate"] == "sol-high" and e["benchmark"] == "or-gpqa"][0]
        # quality (0.8-0.55)/0.35, cost 1-0.1/0.3, time 1-(20-10)/30
        expected = 0.5 * (0.25 / 0.35) + 0.3 * (1 - 0.1 / 0.3) + 0.2 * (1 - 10 / 30)
        self.assertAlmostEqual(sol_or["score"], expected)
        self.assertEqual(sol_or["row"]["quality_value"], "0.8")       # raw values kept

    def test_missing_effort_route_and_metric_gaps_block_composite(self):
        rows = rows_ok()
        rows[0] = row(OR_GROUP, "acme/sol-1", "0.8", "0.10", "20", provider="Acme")       # effort unknown
        rows[1] = row(OR_GROUP, "acme/astra-1", "0.9", "", "40", provider="Acme", effort="xhigh")
        result = sr.score(self.spec, self.reference, rows)
        gaps = {c["candidate"]: c["gaps"] for c in result["candidates"]}
        self.assertEqual(gaps, {"sol-high": {"or-gpqa": "effort_unknown"}, "astra-xhigh": {"or-gpqa": "metric_gap"}})
        self.assertEqual(result["order"], [])

    def test_route_required_on_source_without_route(self):
        spec = base_spec()
        spec["benchmarks"][1]["route_scope"] = "required"
        spec = loaded(spec)
        result = sr.score(spec, sr.build_reference(spec, rows_ok()), rows_ok())
        self.assertEqual({c["gaps"].get("aa-index") for c in result["candidates"]}, {"route_unknown"})

    def test_quality_floor_gates(self):
        rows = rows_ok()
        rows[0] = row(OR_GROUP, "acme/sol-1", "0.4", "0.10", "20", provider="Acme", effort="high")
        result = sr.score(self.spec, self.reference, rows)
        self.assertEqual(result["candidates"][0]["gaps"], {"or-gpqa": "below_floor"})

    def test_clipping_flag_and_threshold(self):
        rows = rows_ok()
        rows[0] = row(OR_GROUP, "acme/sol-1", "0.95", "0.5", "1", provider="Acme", effort="high")
        result = sr.score(self.spec, self.reference, rows)
        sol = [e for e in result["evidence"] if e["candidate"] == "sol-high" and e["benchmark"] == "or-gpqa"][0]
        self.assertEqual(sol["clipped_metrics"], 3)
        self.assertEqual(sol["metric_scores"], {"quality": 1.0, "cost": 0.0, "time": 1.0})
        self.assertTrue(result["clipping"]["or-gpqa"]["over_threshold"])
        self.assertFalse(result["clipping"]["aa-index"]["over_threshold"])

    def test_rank_change_under_full_group_bounds(self):
        rows = [row(OR_GROUP, "acme/sol-1", "0.6", "0.1", "10", provider="Acme", effort="high"),
                row(OR_GROUP, "acme/astra-1", "0.9", "0.4", "10", provider="Acme", effort="xhigh"),
                row(OR_GROUP, "x/costly", "0.0", "100", "10", provider="X")]
        spec = loaded(base_spec(benchmarks=[bench("or-gpqa", OR_GROUP, 0.5)],
                                metric_weights={"quality": 0.4, "time": 0.01, "cost": 0.59}))
        result = sr.score(spec, sr.build_reference(spec, rows), rows)
        self.assertEqual(result["order"], ["sol-high", "astra-xhigh"])
        self.assertEqual(result["full_group_order"], ["astra-xhigh", "sol-high"])
        self.assertTrue(result["rank_changes_under_full_group_bounds"])

    def test_log1p_keeps_zero(self):
        self.assertEqual(sr.transform(0.0, "cost", {"cost": {"kind": "log1p", "scale": 2}}), 0.0)
        score, clipped = sr.normalize(0.0, "cost", [0.0, 3.0], {"cost": {"kind": "log1p", "scale": 2}})
        self.assertEqual((score, clipped), (1.0, False))

    def test_version_mismatch_needs_new_reference(self):
        changed = copy.deepcopy(base_spec())
        changed["benchmarks"][0]["benchmark_version"] = "m2"
        with self.assertRaisesRegex(common.CollectionError, "new reference"):
            sr.score(loaded(changed), self.reference, rows_ok())
        newer = [dict(r, benchmark_version="m2") if r["source"] == "openrouter" else r for r in rows_ok()]
        with self.assertRaisesRegex(common.CollectionError, "versions \\['m2'\\]"):
            sr.score(self.spec, self.reference, newer)

    def test_degenerate_reference_refused(self):
        spec = loaded(base_spec(benchmarks=[bench("or-gpqa", OR_GROUP, 0.5)]))
        one = [row(OR_GROUP, "acme/sol-1", "0.8", "0.1", "20", provider="Acme", effort="high"),
               row(OR_GROUP, "x/weak", "0.1", "0.1", "20", provider="X")]
        with self.assertRaisesRegex(common.CollectionError, "1 complete row"):
            sr.build_reference(spec, one)
        flat = [row(OR_GROUP, m, "0.8", "0.1", "20", provider="Acme", effort="high") for m in ("acme/sol-1", "y/z")]
        with self.assertRaisesRegex(common.CollectionError, "every metric is identical"):
            sr.build_reference(spec, flat)

    def test_flat_metric_neutral_and_outside_value_flagged(self):
        spec = loaded(base_spec(benchmarks=[bench("or-gpqa", OR_GROUP, 0.5)]))
        rows = [row(OR_GROUP, "acme/sol-1", "0.8", "0", "20", provider="Acme", effort="high"),
                row(OR_GROUP, "acme/astra-1", "0.9", "0", "40", provider="Acme", effort="xhigh")]
        reference = sr.build_reference(spec, rows)
        self.assertEqual(reference["benchmarks"]["or-gpqa"]["flat_metrics"], ["cost"])
        result = sr.score(spec, reference, rows)
        self.assertEqual(result["evidence"][0]["metric_scores"]["cost"], 0.5)      # genuine zero, flat
        self.assertEqual(result["benchmarks"]["or-gpqa"]["flat_metrics"], ["cost"])
        later = [dict(rows[0], cost_usd_per_task="0.2"), rows[1]]
        result = sr.score(spec, reference, later)
        self.assertEqual(result["candidates"][0]["gaps"], {"or-gpqa": "outside_flat_reference"})
        self.assertEqual(result["evidence"][0]["outside_flat_metrics"], ["cost"])
        self.assertIsNotNone(result["candidates"][1]["composite"])

    def test_score_identifies_reference_and_captures(self):
        newer = [dict(r, capture_id=r["capture_id"] + "-n", snapshot_date="2026-12-09") for r in rows_ok()]
        ref_new = sr.build_reference(self.spec, newer)
        a = sr.score(self.spec, self.reference, newer)
        b = sr.score(self.spec, ref_new, newer)
        self.assertNotEqual(a["reference_sha256"], b["reference_sha256"])
        self.assertEqual(a["benchmarks"]["or-gpqa"]["reference_capture_id"], "c1")
        self.assertEqual(b["benchmarks"]["or-gpqa"]["reference_capture_id"], "c1-n")
        self.assertEqual((a["benchmarks"]["or-gpqa"]["scored_capture_id"],
                          a["benchmarks"]["or-gpqa"]["scored_snapshot_date"]), ("c1-n", "2026-12-09"))
        self.assertEqual(a["reference_sha256"], sr.reference_digest(self.reference))

    def test_duplicate_cohort_and_row(self):
        twice = rows_ok() + [dict(r, capture_id="c2") for r in rows_ok() if r["source"] == "openrouter"]
        with self.assertRaisesRegex(common.CollectionError, "several captures"):
            sr.build_reference(self.spec, twice)
        with self.assertRaisesRegex(common.CollectionError, "duplicate row"):
            sr.build_reference(self.spec, rows_ok() + [rows_ok()[0]])


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name).resolve() / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("/results/\n")
        self.archive = common.Archive(self.repo)
        with common.StagedCapture(self.archive, "synthetic", "mixed", "c1") as stage:
            stage.write_observations(rows_ok())
            self.capture = stage.publish({"source": "synthetic", "dataset": "mixed", "capture_id": "c1"})
        self.spec = Path(self.tmp.name) / "spec.json"
        self.spec.write_text(json.dumps(base_spec()))

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPTS / "score_roles.py"), "--repo", str(self.repo),
                               *map(str, args)], capture_output=True, text=True)

    def test_end_to_end_and_frozen_reference(self):
        result = self.cli("shortlist", "--spec", self.spec, self.capture)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.cli("reference", "--spec", self.spec, self.capture)
        self.assertEqual(result.returncode, 0, result.stderr)
        reference, = (self.archive.root / "roles" / "coder").glob("reference-*.json")
        again = self.cli("reference", "--spec", self.spec, self.capture)
        self.assertIn("frozen", again.stderr)
        result = self.cli("score", "--spec", self.spec, "--reference", reference, self.capture)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("rank changes under full-group bounds", result.stdout)
        # A second reference from the same spec gets its own score file; neither overwrites the other.
        with common.StagedCapture(self.archive, "synthetic", "mixed", "c2") as stage:
            stage.write_observations([dict(r, capture_id=r["capture_id"] + "b") for r in rows_ok()])
            capture2 = stage.publish({"source": "synthetic", "dataset": "mixed", "capture_id": "c2"})
        reference2 = self.archive.root / "roles" / "coder" / "reference-second.json"
        self.assertEqual(self.cli("reference", "--spec", self.spec, capture2, "--output", reference2).returncode, 0)
        self.assertEqual(self.cli("score", "--spec", self.spec, "--reference", reference2, capture2).returncode, 0)
        scores = sorted((self.archive.root / "roles" / "coder").glob("score-*.json"))
        self.assertEqual(len(scores), 2)
        hashes = {json.loads(p.read_text())["reference_sha256"] for p in scores}
        self.assertEqual(hashes, {hashlib.sha256(reference.read_bytes()).hexdigest(),
                                  hashlib.sha256(reference2.read_bytes()).hexdigest()})
        explicit = self.archive.root / "roles" / "coder" / "chosen.json"
        self.assertEqual(self.cli("score", "--spec", self.spec, "--reference", reference, self.capture,
                                  "--output", explicit).returncode, 0)
        self.assertTrue(explicit.is_file())

    def test_protected_outputs(self):
        before = (self.capture / "observations.csv").read_bytes()
        result = self.cli("shortlist", "--spec", self.spec, self.capture, "--output", self.capture / "observations.csv")
        self.assertIn("inside completed capture", result.stderr)
        self.assertEqual((self.capture / "observations.csv").read_bytes(), before)
        for target in (self.repo / "data" / "x.csv", self.repo / "elsewhere.csv"):
            self.assertNotEqual(self.cli("shortlist", "--spec", self.spec, self.capture, "--output", target).returncode, 0)
        tracked = self.archive.root / "tracked.csv"
        tracked.write_text("x")
        subprocess.run(["git", "-C", str(self.repo), "add", "-f", str(tracked)], check=True)
        self.assertIn("tracked", self.cli("shortlist", "--spec", self.spec, self.capture, "--output", tracked).stderr)


if __name__ == "__main__":
    unittest.main()

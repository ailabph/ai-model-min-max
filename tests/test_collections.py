"""Synthetic-fixture tests. Run with python3 -m unittest discover -s tests."""

from __future__ import annotations

import csv
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import collection_common as common  # noqa: E402
import import_vals  # noqa: E402
import rank_collection  # noqa: E402
import snapshot_artificial_analysis as aa  # noqa: E402
import snapshot_openrouter_benchmarks as orb  # noqa: E402

OR_HEADER = orb.DATASET_COLUMNS["benchmark-leaderboard"]


def or_csv(rows: list[dict]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=OR_HEADER, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in OR_HEADER})
    return buffer.getvalue().encode()


def or_manifest(data: bytes, date: str = "2026-12-01", rows: int | None = None, **changes) -> bytes:
    manifest = {
        "dataset": "benchmark-leaderboard", "snapshot_date": date, "row_count": rows,
        "benchmark_provenance": {"methodology_version": "m" * 64, "last_run_by_benchmark": {}},
        "files": {"csv": {"url": f"{orb.EXPORT_BASE}/benchmark-leaderboard/{date}.csv",
                          "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}},
    }
    manifest["files"]["csv"].update(changes)
    return json.dumps(manifest).encode()


SINGLE_RUN = dict(benchmark="gpqa_diamond", benchmark_page_url="https://openrouter.ai/benchmarks/gpqa-diamond",
                  model_permaslug="acme/m-1-20260101", model_slug="acme/m-1", model_name="Acme M1",
                  provider_name="Acme", accuracy="0.5", accuracy_std_dev="", run_count="1",
                  total_questions="198", avg_cost_per_task_usd="0", avg_duration_per_task_ms="2500",
                  last_run_timestamp="2026-11-30T00:00:00Z")
REPEAT = {**SINGLE_RUN, "model_permaslug": "acme/m-2-20260101", "model_name": "Acme M2",
          "accuracy": "0.7", "accuracy_std_dev": "0.02", "run_count": "3",
          "avg_cost_per_task_usd": "0.01", "avg_duration_per_task_ms": "4000"}


class RepoCase(unittest.TestCase):
    """Each test gets a throwaway git repo with results/ ignored, like the real checkout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name).resolve() / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("/results/\n")
        self.archive = common.Archive(self.repo)

    def tearDown(self):
        self.tmp.cleanup()

    def collect_or(self, data: bytes, manifest: bytes):
        return orb.collect(self.archive, "benchmark-leaderboard", manifest, lambda _url: data, "fixture")

    def observations(self, *parts):
        return common.read_observations(self.archive.capture_dir(*parts) / common.OBSERVATIONS_NAME)


class ArchiveSafetyTests(RepoCase):
    def test_accepts_ignored_archive_file(self):
        target = self.archive.root / "x" / "y" / "z" / "file.csv"
        self.assertEqual(self.archive.check_target(target), target)

    def test_rejects_tracked_file(self):
        target = self.archive.root / "tracked.csv"
        target.parent.mkdir(parents=True)
        target.write_text("x")
        subprocess.run(["git", "-C", str(self.repo), "add", "-f", str(target)], check=True)
        with self.assertRaisesRegex(common.CollectionError, "tracked"):
            self.archive.check_target(target)

    def test_rejects_data_and_outside_paths(self):
        for target in (self.repo / "data" / "x.csv", self.repo / "results" / "other.csv"):
            with self.assertRaises(common.CollectionError):
                self.archive.check_target(target)

    def test_rejects_symlink_escaping_archive(self):
        (self.repo / "data").mkdir()
        self.archive.root.mkdir(parents=True)
        (self.archive.root / "escape").symlink_to(self.repo / "data")
        with self.assertRaises(common.CollectionError):
            self.archive.check_target(self.archive.root / "escape" / "x.csv")

    def test_rejects_symlinked_archive_root(self):
        other = self.repo / ".agents" / "elsewhere"
        other.mkdir(parents=True)
        (self.repo / ".gitignore").write_text("/results/\n/.agents/\n")
        (self.repo / "results").mkdir()
        self.archive.root.symlink_to(other)
        with self.assertRaisesRegex(common.CollectionError, "must stay under"):
            self.archive.check_target(self.archive.root / "a" / "b" / "c" / "x.csv")

    def test_rejects_non_ignored_root(self):
        (self.repo / ".gitignore").write_text("")
        with self.assertRaisesRegex(common.CollectionError, "not git-ignored"):
            self.archive.check_target(self.archive.root / "x.csv")

    def test_failed_staging_leaves_nothing(self):
        with self.assertRaises(RuntimeError):
            with common.StagedCapture(self.archive, "s", "d", "c1") as stage:
                stage.write_text("a.txt", "x")
                raise RuntimeError("boom")
        self.assertFalse(self.archive.capture_dir("s", "d", "c1").exists())
        self.assertEqual(list((self.archive.root / common.STAGING_NAME).iterdir()), [])


class OpenRouterTests(RepoCase):
    def test_units_single_run_and_repeat_rows(self):
        data = or_csv([SINGLE_RUN, REPEAT])
        self.collect_or(data, or_manifest(data, rows=2))
        rows = self.observations("openrouter", "benchmark-leaderboard", "2026-12-01")
        single, repeat = rows
        self.assertEqual(single["duration_seconds_per_task"], "2.5")
        self.assertEqual(single["duration_basis"], "model_generation")
        self.assertEqual((single["run_count"], single["last_run_at"], single["quality_std_dev"]),
                         ("1", "2026-11-30T00:00:00Z", ""))
        self.assertEqual(single["cost_usd_per_task"], "0")
        self.assertEqual((repeat["run_count"], repeat["quality_std_dev"]), ("3", "0.02"))
        self.assertEqual(single["effort"], "")
        self.assertEqual(single["benchmark_version"], "m" * 64)
        saved = self.archive.capture_dir("openrouter", "benchmark-leaderboard", "2026-12-01")
        self.assertEqual((saved / "2026-12-01.csv").read_bytes(), data)

    def test_rerun_is_noop_and_unchanged_is_marked(self):
        data = or_csv([SINGLE_RUN])
        self.collect_or(data, or_manifest(data, rows=1))
        folder = self.archive.capture_dir("openrouter", "benchmark-leaderboard", "2026-12-01")
        before = (folder / "capture.json").read_bytes()
        self.assertEqual(self.collect_or(data, or_manifest(data, rows=1)), 0)
        self.assertEqual((folder / "capture.json").read_bytes(), before)
        self.collect_or(data, or_manifest(data, date="2026-12-02", rows=1))
        later = common.read_capture(self.archive.capture_dir("openrouter", "benchmark-leaderboard", "2026-12-02"))
        self.assertEqual(later["unchanged_from"], "2026-12-01")

    def test_backfill_does_not_become_latest(self):
        data = or_csv([SINGLE_RUN])
        self.collect_or(data, or_manifest(data, date="2026-12-05", rows=1))
        self.collect_or(data, or_manifest(data, date="2026-12-01", rows=1))  # historical --date import, run later
        latest = self.archive.latest_capture("openrouter", "benchmark-leaderboard")
        self.assertEqual(latest.name, "2026-12-05")
        backfill = common.read_capture(self.archive.capture_dir("openrouter", "benchmark-leaderboard", "2026-12-01"))
        self.assertEqual(backfill["unchanged_from"], "")
        self.collect_or(data, or_manifest(data, date="2026-12-03", rows=1))
        middle = common.read_capture(self.archive.capture_dir("openrouter", "benchmark-leaderboard", "2026-12-03"))
        self.assertEqual(middle["unchanged_from"], "2026-12-01")

    def test_capture_order_uses_source_dates(self):
        self.assertEqual(common.capture_order({"board_updated": "2026-12-03", "captured_at": "2026-12-09T00:00:00Z"}),
                         ("2026-12-03", "2026-12-09T00:00:00Z"))
        self.assertEqual(common.capture_order({"captured_at": "2026-12-04T01:00:00Z"}),
                         ("2026-12-04", "2026-12-04T01:00:00Z"))

    def test_bad_inputs_keep_previous_capture(self):
        good = or_csv([SINGLE_RUN])
        self.collect_or(good, or_manifest(good, rows=1))
        bad_header = good.replace(b"avg_duration_per_task_ms", b"avg_duration_ms")
        cases = {
            "SHA-256": (good, or_manifest(good, date="2026-12-02", rows=1, sha256="0" * 64)),
            "bytes": (good, or_manifest(good, date="2026-12-02", rows=1, bytes=len(good) + 1)),
            "rows": (good, or_manifest(good, date="2026-12-02", rows=5)),
            "missing columns": (bad_header, or_manifest(bad_header, date="2026-12-02", rows=1)),
            "dated export": (good, or_manifest(good, date="2026-12-02", rows=1, url="https://evil/x.csv")),
        }
        for reason, (data, manifest) in cases.items():
            with self.subTest(reason), self.assertRaisesRegex(common.CollectionError, reason):
                self.collect_or(data, manifest)
        self.assertEqual([p.name for p in self.archive.complete_captures("openrouter", "benchmark-leaderboard")],
                         ["2026-12-01"])

    def test_cli_offline_fixture(self):
        data = or_csv([SINGLE_RUN])
        folder = Path(self.tmp.name)
        (folder / "m.json").write_bytes(or_manifest(data, rows=1))
        (folder / "d.csv").write_bytes(data)
        result = run_cli("snapshot_openrouter_benchmarks.py", "--manifest-file", folder / "m.json",
                         "--csv-file", folder / "d.csv", "--repo", self.repo)
        self.assertEqual(result.returncode, 0, result.stderr)


def aa_item(model_id: str, name: str, slug: str, index=50, cost=1.5, seconds=120):
    return {"id": model_id, "name": name, "slug": slug, "model_creator": {"name": "Acme"},
            "evaluations": {aa.INDEX: index},
            f"{aa.INDEX}_cost": {"cost_per_task": {"total_cost": cost}},
            "performance_v3": {} if seconds is None else {"time_per_task_seconds": seconds}}


def aa_page(items, page=1, has_more=False, version=4, tier="pro", total=None):
    total = total if total is not None else page + 1 if has_more else page
    return json.dumps({"tier": tier, "data": items, "intelligence_index_version": version,
                       "pagination": {"page": page, "page_size": 200, "total_pages": total,
                                      "has_more": has_more}}).encode()


class ArtificialAnalysisTests(RepoCase):
    def read(self, pages, endpoint="pro"):
        return aa.read_pages(self.pages(*pages) if isinstance(pages, tuple) else self.pages(pages), endpoint)

    def pages(self, *pages):
        return lambda number: pages[number - 1] if number <= len(pages) else None

    def test_distinct_ids_same_slug_and_missing_timing(self):
        pages = self.read((
            aa_page([aa_item("a1", "Acme M (high)", "acme-m")], has_more=True),
            aa_page([aa_item("a2", "Acme M (low)", "acme-m", seconds=None)], page=2)))
        aa.publish_pages(self.archive, pages, "pro", "c1", "fixture")
        rows = self.observations("artificial-analysis", "language-models-pro", "c1")
        self.assertEqual([r["model_id"] for r in rows], ["a1", "a2"])
        self.assertEqual([r["effort"] for r in rows], ["high", "low"])
        self.assertEqual(rows[0]["effort_source"], "derived_from_name")
        self.assertEqual(rows[0]["model_name"], "Acme M (high)")
        self.assertEqual((rows[0]["duration_seconds_per_task"], rows[1]["duration_seconds_per_task"]), ("120", ""))
        meta = common.read_capture(self.archive.capture_dir("artificial-analysis", "language-models-pro", "c1"))
        self.assertEqual((meta["page_count"], meta["intelligence_index_version"]), (2, "4"))
        self.assertIn("page-002.json", meta["files"])

    def test_page_validation(self):
        item = aa_item("a1", "A", "a")

        def page(**changes):
            payload = json.loads(aa_page([item]))
            for key, value in changes.items():
                target = payload["pagination"] if key in ("page", "has_more", "total_pages") else payload
                if value is None:
                    target.pop(key)
                else:
                    target[key] = value
            return json.dumps(payload).encode()

        cases = {
            "empty data": (page(data=[]), "empty"),
            "missing has_more": (page(has_more=None), "has_more"),
            "missing page": (page(page=None), "pagination.page"),
            "missing total_pages": (page(total_pages=None), "total_pages"),
            "zero total_pages": (page(total_pages=0), "total_pages"),
            "text total_pages": (page(total_pages="1"), "total_pages"),
            "total contradicts has_more": (page(total_pages=3), "total_pages"),
            "missing version": (page(intelligence_index_version=None), "intelligence_index_version"),
            "missing tier": (page(tier=None), "tier None"),
            "free tier on pro endpoint": (page(tier="free"), "tier 'free'"),
            "unknown tier": (page(tier="enterprise"), "tier 'enterprise'"),
        }
        for name, (data, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(common.CollectionError, message):
                self.read((data))

    def test_free_endpoint_accepts_paid_accounts_and_tier_must_be_stable(self):
        for tier in ("free", "pro", "commercial"):
            self.assertEqual(len(self.read((aa_page([aa_item("a1", "A", "a")], tier=tier)), "free")), 1)
        self.assertEqual(len(self.read((aa_page([aa_item("a1", "A", "a")], tier="commercial")))), 1)
        with self.assertRaisesRegex(common.CollectionError, "differ from page 1"):
            self.read((aa_page([aa_item("a1", "A", "a")], has_more=True, tier="pro"),
                       aa_page([aa_item("a2", "B", "b")], page=2, tier="commercial")))
        with self.assertRaisesRegex(common.CollectionError, "differ from page 1"):
            self.read((aa_page([aa_item("a1", "A", "a")], has_more=True, total=2),
                       aa_page([aa_item("a2", "B", "b")], page=2, has_more=True, total=3)))

    def test_ambiguous_effort_stays_blank(self):
        self.assertEqual(aa.derive_effort("Acme (ultra)"), ("ultra", "derived_from_name"))
        self.assertEqual(aa.derive_effort("Acme (Reasoning) (high)"), ("", ""))
        self.assertEqual(aa.derive_effort("Acme Ultra"), ("", ""))

    def test_incomplete_pagination_and_version_change(self):
        with self.assertRaisesRegex(common.CollectionError, "Incomplete"):
            self.read((aa_page([aa_item("a1", "A", "a")], has_more=True)))
        pages = self.read((aa_page([aa_item("a1", "A", "a")], has_more=True),
                                         aa_page([aa_item("a2", "B", "b")], page=2, version=5)))
        with self.assertRaisesRegex(common.CollectionError, "version changed"):
            aa.publish_pages(self.archive, pages, "pro", "c1", "fixture")
        self.assertEqual(self.archive.complete_captures("artificial-analysis", "language-models-pro"), [])

    def test_duplicate_id_rejected(self):
        pages = self.read((aa_page([aa_item("a1", "A", "a"), aa_item("a1", "B", "b")])))
        with self.assertRaisesRegex(common.CollectionError, "duplicate id"):
            aa.publish_pages(self.archive, pages, "pro", "c1", "fixture")

    def test_free_tier_leaves_timing_blank(self):
        pages = self.read((aa_page([aa_item("a1", "A", "a", seconds=99)], tier="pro")), "free")
        aa.publish_pages(self.archive, pages, "free", "c1", "fixture")
        meta = common.read_capture(self.archive.capture_dir("artificial-analysis", "language-models-free", "c1"))
        self.assertEqual((meta["tier"], meta["account_tier"]), ("free", "pro"))
        row, = self.observations("artificial-analysis", "language-models-free", "c1")
        self.assertEqual((row["duration_seconds_per_task"], row["duration_basis"]), ("", "estimated_benchmark_task"))
        groups = rank_collection.rank([row])
        self.assertEqual(next(iter(groups.values()))[0]["rank"], "")

    def test_missing_key_makes_no_request(self):
        env = {k: v for k, v in os.environ.items() if k != "AA_API_KEY"}
        result = run_cli("snapshot_artificial_analysis.py", "--tier", "pro", "--repo", self.repo, env=env)
        self.assertEqual(result.returncode, 1)
        self.assertIn("AA_API_KEY is not set", result.stderr)

    def test_key_only_sent_to_provider_origin(self):
        for url in ("http://artificialanalysis.ai/api", "https://artificialanalysis.ai.evil.com/api",
                    "https://evil.com/api"):
            with self.assertRaisesRegex(common.CollectionError, "outside"):
                aa.fetch_page(url, "secret")

    def test_quota_response_hides_body(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "http://example.invalid/")
                    self.end_headers()
                    return
                self.send_response(429)
                self.send_header("Retry-After", "30")
                self.end_headers()
                self.wfile.write(b"secret-body key=abc")

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with self.assertRaises(common.CollectionError) as caught:
                common.http_get(f"{base}/q", {"x-api-key": "k"}, secret=True)
            self.assertIn("HTTP 429 (Retry-After 30)", str(caught.exception))
            self.assertNotIn("secret-body", str(caught.exception))
            with self.assertRaisesRegex(common.CollectionError, "redirect"):
                common.http_get(f"{base}/redirect", {"x-api-key": "k"}, secret=True)
        finally:
            server.shutdown()
            server.server_close()

    def test_fixture_cli(self):
        folder = Path(self.tmp.name) / "pages"
        folder.mkdir()
        (folder / "page-001.json").write_bytes(aa_page([aa_item("a1", "A (high)", "a")]))
        result = run_cli("snapshot_artificial_analysis.py", "--tier", "pro", "--fixture-dir", folder,
                         "--capture-id", "fx", "--repo", self.repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        # Fixture runs stay out of the real dataset and its default latest lookup.
        self.assertIsNone(self.archive.latest_capture("artificial-analysis", "language-models-pro"))
        capture = self.archive.latest_capture("artificial-analysis", "language-models-pro-fixture")
        self.assertEqual(capture.name, "fx")
        self.assertTrue(common.read_capture(capture)["fixture"])
        row, = common.read_observations(capture / "observations.csv")
        self.assertEqual(row["dataset"], "language-models-pro-fixture")
        result = run_cli("rank_collection.py", "--repo", self.repo, "rank", "--latest",
                         "artificial-analysis/language-models-pro")
        self.assertIn("No complete capture", result.stderr)
        result = run_cli("snapshot_artificial_analysis.py", "--check", "pro", "--fixture-dir", folder,
                         "--repo", self.repo)
        self.assertIn("endpoint=pro account_tier=pro total_pages=1 models_on_page_1=1", result.stdout)


class ValsTests(RepoCase):
    def test_seconds_header_and_provenance_identity(self):
        path = self.write("s.csv", "Model,Accuracy,Cost / Test,duration_seconds_per_test\nA,50%,$1,447\n")
        self.assertEqual(self.run_vals(path, "overall").returncode, 0)
        self.assertIn("Unchanged", self.run_vals(path, "overall").stdout)
        self.assertEqual(self.run_vals(path, "overall", "--timing", "agentic").returncode, 0)
        captures = self.archive.complete_captures("vals-ai", "vals-index-overall")
        self.assertEqual(len(captures), 2)
        bases = set()
        for capture in captures:
            row, = common.read_observations(capture / "observations.csv")
            self.assertEqual((row["duration_seconds_per_task"], row["duration_precision"]), ("447", "as_given"))
            bases.add(row["duration_basis"])
        self.assertEqual(bases, {"reported_test_duration", "agent_wall_clock"})

    def test_duration_display_precision(self):
        self.assertEqual(import_vals.parse_duration("41m47s", "t"), ("2507", "second"))
        self.assertEqual(import_vals.parse_duration("7m27s", "t"), ("447", "second"))
        self.assertEqual(import_vals.parse_duration("1h26m", "t"), ("5160", "minute"))
        self.assertEqual(import_vals.parse_duration("-", "t"), ("", ""))
        with self.assertRaises(common.CollectionError):
            import_vals.parse_duration("31.31m", "t")

    def write(self, name: str, text: str) -> Path:
        path = Path(self.tmp.name) / name
        path.write_text(text)
        return path

    def run_vals(self, path, view, *extra):
        return run_cli("import_vals.py", path, "--view", view, "--source-url", "https://www.vals.ai/benchmarks/vals_index",
                       "--index-version", "v2", "--board-updated", "2026-12-03", "--captured-at", "2026-12-04T10:00:00Z",
                       "--capture-method", "manual", "--repo", self.repo, *extra)

    def test_overall_import(self):
        path = self.write("overall.csv", "Model,Accuracy,Cost / Test,Duration / Test,Tokens / Test\n"
                                         "Acme M1,61.2%,$0.42,41m47s,31.31m\n"
                                         "Acme M2,55.0%,-,1h26m,\n")
        result = self.run_vals(path, "overall", "--note", "sample")
        self.assertEqual(result.returncode, 0, result.stderr)
        capture, = self.archive.complete_captures("vals-ai", "vals-index-overall")
        rows = common.read_observations(capture / "observations.csv")
        self.assertEqual([r["duration_seconds_per_task"] for r in rows], ["2507", "5160"])
        self.assertEqual([r["duration_precision"] for r in rows], ["second", "minute"])
        self.assertEqual(rows[0]["duration_raw"], "41m47s")
        self.assertEqual(rows[0]["tokens_raw"], "31.31m")
        self.assertEqual((rows[0]["cost_usd_per_task"], rows[1]["cost_usd_per_task"]), ("0.42", ""))
        self.assertEqual(rows[0]["duration_basis"], "reported_test_duration")
        self.assertEqual(common.read_capture(capture)["note"], "sample")
        again = self.run_vals(path, "overall")
        self.assertIn("Unchanged", again.stdout)

    def test_effort_view_separate_and_duration_blank(self):
        path = self.write("effort.json", json.dumps([
            {"Model": "Acme M1", "Effort": "high", "Accuracy (%)": "60", "Cost / Test": "$0.50"},
            {"Model": "Acme M1", "Effort": "low", "Accuracy (%)": "50", "Cost / Test": "$0.10"}]))
        self.assertEqual(self.run_vals(path, "effort").returncode, 0)
        capture, = self.archive.complete_captures("vals-ai", "vals-index-effort")
        rows = common.read_observations(capture / "observations.csv")
        self.assertEqual({r["duration_seconds_per_task"] for r in rows}, {""})
        self.assertEqual({r["duration_basis"] for r in rows}, {""})
        group = next(iter(rank_collection.rank(rows).values()))
        self.assertEqual([r["rank"] for r in group], ["1", "2"])
        self.assertEqual(group[0]["metrics_used"], "quality+cost")

    def test_accuracy_unit_must_be_labeled(self):
        # An ambiguous fraction under a generic header never reaches the 0-100 group.
        for body in ("A,0.7006,$1,7m27s\n", "A,70%,$1,7m27s\nB,0.5,$1,7m27s\n"):
            path = self.write("amb.csv", "Model,Accuracy,Cost / Test,Duration / Test\n" + body)
            result = self.run_vals(path, "overall")
            self.assertIn("has no %", result.stderr)
        self.assertEqual(self.archive.complete_captures("vals-ai", "vals-index-overall"), [])
        path = self.write("pct.csv", "Model,Accuracy (%),Cost / Test,Duration / Test\nA,70.06,$1,7m27s\nB,,$1,7m27s\n")
        self.assertEqual(self.run_vals(path, "overall").returncode, 0)
        capture, = self.archive.complete_captures("vals-ai", "vals-index-overall")
        rows = common.read_observations(capture / "observations.csv")
        self.assertEqual([r["quality_value"] for r in rows], ["70.06", ""])

    def test_effort_duration_rejected_and_missing_column(self):
        path = self.write("e.csv", "Model,Effort,Accuracy,Cost / Test,Duration / Test\nA,high,50%,$1,7m27s\n")
        result = self.run_vals(path, "effort")
        self.assertIn("effort rows keep duration blank", result.stderr)
        path = self.write("o.csv", "Model,Accuracy,Cost / Test\nA,50,$1\n")
        self.assertIn("missing columns for the overall view: duration", self.run_vals(path, "overall").stderr)
        path = self.write("j.json", json.dumps([{"Model": "A", "Accuracy": "5"}]))
        self.assertIn("row 1: missing columns for the effort view: cost", self.run_vals(path, "effort").stderr)
        self.assertEqual(self.archive.complete_captures("vals-ai", "vals-index-overall"), [])


def obs(**values):
    base = dict(source="s", dataset="d", view="v", benchmark="b", quality_metric="accuracy",
                cost_basis="c", duration_basis="t", model_id="m", capture_id="c1")
    return common.observation(**{**base, **values})


class RankingTests(unittest.TestCase):
    def test_zero_cost_valid_and_missing_metric_unranked(self):
        rows = [obs(model_id="a", quality_value="0.9", cost_usd_per_task="0", duration_seconds_per_task="10"),
                obs(model_id="b", quality_value="0.5", cost_usd_per_task="1", duration_seconds_per_task="20"),
                obs(model_id="c", quality_value="0.8", cost_usd_per_task="", duration_seconds_per_task="5")]
        group, = rank_collection.rank(rows).values()
        self.assertEqual([(r["model_id"], r["rank"]) for r in group], [("a", "1"), ("b", "2"), ("c", "")])
        self.assertEqual(group[0]["minmax_score"], "100.000000")
        self.assertEqual(group[2]["cost_normalized"], "")

    def test_unlike_groups_never_mixed(self):
        rows = [obs(model_id="a", quality_value="1", cost_usd_per_task="1", duration_seconds_per_task="1"),
                obs(model_id="b", quality_value="1", cost_usd_per_task="1", duration_seconds_per_task="1",
                    duration_basis="other"),
                obs(model_id="c", quality_value="1", cost_usd_per_task="1", duration_seconds_per_task="1", view="v2")]
        rows += [obs(model_id="d", quality_value="1", cost_usd_per_task="1", duration_seconds_per_task="1",
                     capture_id="c2"),
                 obs(model_id="e", quality_value="1", cost_usd_per_task="1", duration_seconds_per_task="1",
                     harness="search=x")]
        groups = rank_collection.rank(rows)
        self.assertEqual(len(groups), 5)
        self.assertTrue(all(len(members) == 1 for members in groups.values()))

    def test_compare_matches_identity_and_refuses_unlike(self):
        old = [obs(model_id="a", quality_value="0.5", cost_usd_per_task="1"), obs(model_id="gone")]
        new = [obs(model_id="a", quality_value="0.6", cost_usd_per_task="1", capture_id="c2"), obs(model_id="fresh")]
        rows = {r["model_id"]: r for r in rank_collection.compare(old, new)}
        self.assertEqual(rows["a"]["delta_quality_value"], "0.1")
        self.assertEqual((rows["a"]["changed"], rows["gone"]["changed"]), ("yes", "yes"))
        same, = rank_collection.compare([obs(quality_value="0.50")], [obs(quality_value="0.5")])
        self.assertEqual(same["changed"], "")
        self.assertEqual((rows["gone"]["status"], rows["fresh"]["status"]), ("only_old", "only_new"))
        with self.assertRaisesRegex(common.CollectionError, "unlike"):
            rank_collection.compare(old, [obs(model_id="a", duration_basis="other")])
        # A mismatch on one identity is caught even when another row in the view matches.
        mixed = [obs(model_id="a", quality_value="0.6"), obs(model_id="gone", cost_basis="other")]
        with self.assertRaisesRegex(common.CollectionError, "unlike"):
            rank_collection.compare(old, mixed)

    def test_rank_rejects_duplicate_identity(self):
        row = obs(quality_value="1", cost_usd_per_task="1", duration_seconds_per_task="1")
        with self.assertRaisesRegex(common.CollectionError, "Duplicate observation"):
            rank_collection.rank([row, dict(row)])

    def test_compare_version_change_has_no_delta(self):
        old = [obs(model_id="a", quality_value="0.5", benchmark_version="1")]
        new = [obs(model_id="a", quality_value="0.7", benchmark_version="2")]
        row, = rank_collection.compare(old, new)
        self.assertEqual((row["version_changed"], row["delta_quality_value"]), ("yes", ""))
        self.assertEqual((row["old_quality_value"], row["new_quality_value"]), ("0.5", "0.7"))


class OutputGuardTests(RepoCase):
    def test_rank_output_cannot_overwrite_capture(self):
        data = or_csv([SINGLE_RUN])
        orb.collect(self.archive, "benchmark-leaderboard", or_manifest(data, rows=1), lambda _u: data, "fx")
        capture = self.archive.capture_dir("openrouter", "benchmark-leaderboard", "2026-12-01")
        before = (capture / "observations.csv").read_bytes()
        for target in (capture / "observations.csv", capture / "ranked.csv"):
            result = run_cli("rank_collection.py", "--repo", self.repo, "rank", capture, "--output", target)
            self.assertIn("inside completed capture", result.stderr)
        self.assertEqual((capture / "observations.csv").read_bytes(), before)
        result = run_cli("rank_collection.py", "--repo", self.repo, "rank", capture)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.archive.root / "rankings/openrouter/benchmark-leaderboard/2026-12-01.csv").is_file())


def run_cli(script: str, *args, env=None):
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                          capture_output=True, text=True, env=env)


if __name__ == "__main__":
    unittest.main()

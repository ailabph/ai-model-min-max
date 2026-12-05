"""Shared archive, safety, and observation helpers for benchmark collectors.

Every collector writes a capture to
``results/collections/<source>/<dataset>/<capture-id>/`` and nowhere else.
A capture is built in a private staging directory and renamed into place only
once every file is written, so a failed run never replaces or damages the last
complete capture. ``capture.json`` is the completion marker.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, DecimalException
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_RELATIVE = Path("results/collections")
STAGING_NAME = ".staging"
CAPTURE_MARKER = "capture.json"
OBSERVATIONS_NAME = "observations.csv"
USER_AGENT = "ai-model-min-max-collector/1"

# One row per (source, view, benchmark, model, provider, effort, harness).
# Quality, cost, and duration keep their source meaning in the *_basis columns,
# so the ranker only compares rows whose bases match.
OBSERVATION_FIELDS = (
    "source", "dataset", "view", "capture_id", "snapshot_date", "captured_at", "source_url",
    "benchmark", "benchmark_version", "harness",
    "model_id", "model_slug", "model_name", "provider", "effort", "effort_source",
    "quality_metric", "quality_value", "quality_scale",
    "cost_usd_per_task", "cost_basis",
    "duration_seconds_per_task", "duration_basis", "duration_raw", "duration_precision",
    "sample_count", "run_count", "quality_std_dev", "last_run_at", "tokens_raw",
    "source_row_ref",
)
MISSING_TEXT = {"", "-", "--", "—", "–", "n/a", "na", "null", "none"}


class CollectionError(ValueError):
    """A collection failed; the previous complete capture is untouched."""


# ---------------------------------------------------------------- numbers


def decimal_or_blank(value: object, where: str, *, allow_negative: bool = False) -> str:
    """Return a canonical decimal string, or "" for a missing value. Zero stays "0"."""
    if value is None:
        return ""
    if isinstance(value, bool):
        raise CollectionError(f"{where}: expected a number, got a boolean")
    text = str(value).strip()
    if text.casefold() in MISSING_TEXT:
        return ""
    try:
        number = Decimal(text)
    except DecimalException:
        raise CollectionError(f"{where}: expected a number, got {text!r}") from None
    if not number.is_finite() or (number < 0 and not allow_negative):
        raise CollectionError(f"{where}: expected a finite, non-negative number, got {text!r}")
    return text


def ms_to_seconds(value: str) -> str:
    """Convert milliseconds to seconds, keeping blanks blank."""
    if value == "":
        return ""
    result = Decimal(value) * Decimal("0.001")
    return format(result.normalize(), "f") if result else "0"


# ---------------------------------------------------------------- hashing / time


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- HTTP


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise CollectionError(f"Refusing redirect from {req.full_url} to {newurl}")


def http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 60,
             *, secret: bool = False) -> tuple[bytes, dict[str, str]]:
    """GET a URL. With ``secret=True`` redirects are refused and error bodies are never echoed."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    opener = urllib.request.build_opener(_NoRedirect) if secret else urllib.request.build_opener()
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.read(), {key.lower(): value for key, value in response.headers.items()}
    except urllib.error.HTTPError as error:
        with error:
            if secret:
                retry = (error.headers.get("Retry-After") or "").strip()
                retry_note = f" (Retry-After {retry})" if retry.isdigit() else ""
                raise CollectionError(f"GET {url} failed with HTTP {error.code}{retry_note}") from None
            body = error.read(500).decode("utf-8", "replace")
            raise CollectionError(f"GET {url} failed with HTTP {error.code}: {body.strip()}") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise CollectionError(f"GET {url} failed: {error}") from None


# ---------------------------------------------------------------- archive safety


@dataclass(frozen=True)
class Archive:
    """The ignored archive root of one repository checkout."""

    repo: Path

    @property
    def root(self) -> Path:
        return self.repo / ARCHIVE_RELATIVE

    def check_target(self, path: Path) -> Path:
        """Fail closed unless ``path`` is an ignored, untracked file under the archive root."""
        path = Path(os.path.abspath(path))
        repo = self.repo.resolve()
        # Anchor on the literal archive path. Resolving it first would accept a
        # symlinked results/collections that points somewhere else.
        archive = repo / ARCHIVE_RELATIVE
        resolved = path.resolve()
        if path.is_symlink():
            raise CollectionError(f"Refusing to write through a symlink: {path}")
        if not resolved.is_relative_to(archive):
            raise CollectionError(f"Output must stay under {archive}, got {resolved}")
        if resolved.is_relative_to(repo / "data"):
            raise CollectionError(f"Refusing to write under data/: {resolved}")
        relative = resolved.relative_to(repo)
        tracked = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--error-unmatch", "--", str(relative)],
            capture_output=True,
        )
        if tracked.returncode == 0:
            raise CollectionError(f"Refusing to overwrite a tracked file: {relative}")
        ignored = subprocess.run(
            ["git", "-C", str(repo), "check-ignore", "-q", "--no-index", "--", str(relative)],
            capture_output=True,
        )
        if ignored.returncode != 0:
            raise CollectionError(f"Output is not git-ignored: {relative}")
        return resolved

    def capture_dir(self, source: str, dataset: str, capture_id: str) -> Path:
        for part in (source, dataset, capture_id):
            if not part or part.startswith(".") or "/" in part or "\\" in part:
                raise CollectionError(f"Invalid archive path component: {part!r}")
        return self.root / source / dataset / capture_id

    def complete_captures(self, source: str, dataset: str) -> list[Path]:
        folder = self.root / source / dataset
        if not folder.is_dir():
            return []
        return sorted(p for p in folder.iterdir() if p.is_dir() and (p / CAPTURE_MARKER).is_file())

    def latest_capture(self, source: str, dataset: str, before: str | None = None) -> Path | None:
        """Newest complete capture by source snapshot date, then capture time.

        With ``before``, only captures whose source snapshot date is earlier count,
        so a backfilled historical import never outranks a newer snapshot.
        """
        keyed = [(capture_order(read_capture(p)), p) for p in self.complete_captures(source, dataset)]
        if before is not None:
            keyed = [(key, p) for key, p in keyed if key[0] < before]
        return max(keyed)[1] if keyed else None


def read_capture(folder: Path) -> dict:
    with (folder / CAPTURE_MARKER).open(encoding="utf-8") as file:
        return json.load(file)


def capture_order(meta: dict) -> tuple[str, str]:
    """(source snapshot date, capture time). Vals uses board_updated; AA falls back to captured_at."""
    captured = meta.get("captured_at", "")
    snapshot = meta.get("snapshot_date") or meta.get("board_updated") or captured[:10]
    return snapshot, captured


class StagedCapture:
    """Write files privately, then publish them as one directory rename.

    Publishing never replaces an existing capture. An exception inside the
    ``with`` block deletes the staging directory and leaves the archive as it was.
    """

    def __init__(self, archive: Archive, source: str, dataset: str, capture_id: str):
        self.archive = archive
        self.final = archive.capture_dir(source, dataset, capture_id)
        self.files: dict[str, str] = {}
        self.stage: Path | None = None

    def __enter__(self) -> "StagedCapture":
        if self.final.exists():
            raise CollectionError(f"Capture already exists: {self.final}")
        self.archive.check_target(self.final / CAPTURE_MARKER)
        staging_root = self.archive.root / STAGING_NAME
        self.archive.check_target(staging_root / "probe")
        staging_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.stage = Path(tempfile.mkdtemp(prefix="capture-", dir=staging_root))
        return self

    def write_bytes(self, name: str, data: bytes) -> Path:
        if "/" in name or name.startswith("."):
            raise CollectionError(f"Invalid capture file name: {name!r}")
        self.archive.check_target(self.final / name)
        path = self.stage / name
        path.write_bytes(data)
        self.files[name] = sha256_bytes(data)
        return path

    def write_text(self, name: str, text: str) -> Path:
        return self.write_bytes(name, text.encode("utf-8"))

    def write_observations(self, rows: list[dict[str, str]]) -> Path:
        return self.write_text(OBSERVATIONS_NAME, observations_csv(rows))

    def publish(self, metadata: dict) -> Path:
        metadata = {**metadata, "files": dict(sorted(self.files.items()))}
        self.write_text(CAPTURE_MARKER, json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        self.final.parent.mkdir(parents=True, exist_ok=True)
        self.archive.check_target(self.final / CAPTURE_MARKER)
        if self.final.exists():
            raise CollectionError(f"Capture appeared during collection: {self.final}")
        os.rename(self.stage, self.final)
        self.stage = None
        return self.final

    def __exit__(self, *exc) -> None:
        if self.stage is not None:
            shutil.rmtree(self.stage, ignore_errors=True)


# ---------------------------------------------------------------- observations


def observation(**values: str) -> dict[str, str]:
    unknown = set(values) - set(OBSERVATION_FIELDS)
    if unknown:
        raise CollectionError(f"Unknown observation fields: {', '.join(sorted(unknown))}")
    return {field: "" if values.get(field) is None else str(values.get(field, "")) for field in OBSERVATION_FIELDS}


def observations_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=OBSERVATION_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def read_observations(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        missing = set(OBSERVATION_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise CollectionError(f"{path}: not an observations CSV, missing {', '.join(sorted(missing))}")
        return list(reader)


def report_publish(final: Path, rows: int, note: str = "") -> None:
    print(f"Published {rows} observations to {final}{note}")

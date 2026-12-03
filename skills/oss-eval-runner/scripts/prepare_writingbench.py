#!/usr/bin/env python3
"""Download and prepare the official WritingBench benchmark queries.

Source: https://github.com/X-PLUG/WritingBench (Apache-2.0), file
``benchmark_query/benchmark_all.jsonl`` — 1000 generative-writing queries, each
carrying exactly five instance-specific evaluation criteria in ``checklist``.

The prepared JSONL is an immutable input snapshot for ``self_eval.py``. Every
row keeps the raw ``query`` as the rollout prompt and stores the official
per-query ``checklist`` (five criteria, each with the five tier rubrics) plus
``domain1``/``domain2``/``lang`` under ``metadata`` so the judge can reproduce
the official per-criterion scoring. WritingBench ships no ground-truth answer,
so no ``reference`` is emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPOSITORY = "X-PLUG/WritingBench"
DEFAULT_REVISION = "ae2d5176449b7b769815482641d35926f26793eb"
SOURCE_RELPATH = "benchmark_query/benchmark_all.jsonl"
RAW_BASE = "https://raw.githubusercontent.com/X-PLUG/WritingBench"

EXPECTED_ROWS = 1000
CRITERION_KEYS = ("name", "criteria_description", "1-2", "3-4", "5-6", "7-8", "9-10")
CRITERIA_PER_QUERY = 5
VALID_LANGS = {"zh", "en"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require_text(row: dict[str, Any], field: str, where: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: field {field!r} must be non-empty text")
    return value


def fetch_bytes(url: str) -> bytes:
    for attempt in range(1, 9):
        try:
            return urllib.request.urlopen(url, timeout=180).read()
        except urllib.error.HTTPError as exc:
            if exc.code not in {408, 425, 429, 500, 502, 503, 504} or attempt == 8:
                raise
            retry_after = exc.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt, 30)
            time.sleep(delay)
        except (TimeoutError, urllib.error.URLError):
            if attempt == 8:
                raise
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"failed to download {url}")


def download_source(source_path: Path, revision: str) -> None:
    source_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.is_file() and source_path.stat().st_size:
        return
    url = f"{RAW_BASE}/{revision}/{SOURCE_RELPATH}"
    data = fetch_bytes(url)
    temporary = source_path.with_suffix(source_path.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(source_path)


def validate_criterion(criterion: Any, where: str) -> None:
    if not isinstance(criterion, dict):
        raise ValueError(f"{where}: each checklist entry must be an object")
    if tuple(criterion.keys()) != CRITERION_KEYS:
        raise ValueError(
            f"{where}: checklist entry keys must be exactly {list(CRITERION_KEYS)}, "
            f"got {list(criterion.keys())}"
        )
    for key in CRITERION_KEYS:
        value = criterion[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{where}: checklist field {key!r} must be non-empty text")


def prepare(source_path: Path, output: Path, revision: str) -> dict[str, Any]:
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    manifest_path = output.with_suffix(".manifest.json")
    if manifest_path.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {manifest_path}")
    if not source_path.is_file():
        raise SystemExit(f"source file does not exist: {source_path} (use --download)")

    source_bytes = source_path.read_bytes()
    source_sha256 = sha256_bytes(source_bytes)

    seen: set[str] = set()
    lang_counts: dict[str, int] = {"zh": 0, "en": 0}
    domain_counts: dict[str, int] = {}
    rows = 0

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output.name + ".", suffix=".part", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for line_number, line in enumerate(source_bytes.decode("utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                where = f"{source_path.name}:{line_number}"
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"{where}: each line must be a JSON object")

                index = record.get("index")
                if not isinstance(index, int) or isinstance(index, bool):
                    raise ValueError(f"{where}: index must be an integer")
                item_id = str(index)
                if item_id in seen:
                    raise ValueError(f"{where}: duplicate index {index}")
                seen.add(item_id)

                query = require_text(record, "query", where)
                domain1 = require_text(record, "domain1", where)
                domain2 = require_text(record, "domain2", where)
                lang = require_text(record, "lang", where)
                if lang not in VALID_LANGS:
                    raise ValueError(f"{where}: lang must be one of {sorted(VALID_LANGS)}")

                checklist = record.get("checklist")
                if not isinstance(checklist, list) or len(checklist) != CRITERIA_PER_QUERY:
                    raise ValueError(
                        f"{where}: checklist must be a list of exactly "
                        f"{CRITERIA_PER_QUERY} criteria"
                    )
                names: set[str] = set()
                for criterion in checklist:
                    validate_criterion(criterion, where)
                    names.add(criterion["name"])
                if len(names) != CRITERIA_PER_QUERY:
                    raise ValueError(f"{where}: checklist criterion names must be unique")

                row = {
                    "id": item_id,
                    "prompt": query,
                    "metadata": {
                        "index": index,
                        "domain1": domain1,
                        "domain2": domain2,
                        "lang": lang,
                        "checklist": checklist,
                    },
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows += 1
                lang_counts[lang] += 1
                domain_counts[domain1] = domain_counts.get(domain1, 0) + 1
        Path(temporary_name).replace(output)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise

    if rows != EXPECTED_ROWS:
        output.unlink(missing_ok=True)
        raise ValueError(f"expected {EXPECTED_ROWS} rows, prepared {rows}")

    output_sha256 = sha256_bytes(output.read_bytes())
    manifest = {
        "schema_version": "1.0",
        "dataset": "WritingBench",
        "repository": REPOSITORY,
        "revision": revision,
        "license": "Apache-2.0",
        "source_relpath": SOURCE_RELPATH,
        "source_sha256": source_sha256,
        "rows": rows,
        "criteria_per_query": CRITERIA_PER_QUERY,
        "lang": lang_counts,
        "domain1": domain_counts,
        "output": str(output.resolve()),
        "output_sha256": output_sha256,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        key: manifest[key]
        for key in ("output", "rows", "lang", "domain1", "output_sha256", "source_sha256")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path, required=True,
                        help="Path to the official benchmark_all.jsonl (downloaded here with --download)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Path for the prepared immutable JSONL snapshot")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--download", action="store_true",
                        help="Download benchmark_all.jsonl from GitHub if --source-file is absent")
    args = parser.parse_args()
    if args.download:
        download_source(args.source_file, args.revision)
    print(json.dumps(prepare(args.source_file, args.output, args.revision), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

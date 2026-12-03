#!/usr/bin/env python3
"""Download and prepare the official MultiChallenge benchmark conversations.

Source: the official ``ScaleAI/MultiChallenge`` HuggingFace dataset
(``data/test-*.parquet``) — the revised release (266 multi-turn conversations,
updated 2026-03), each scored on a single instance-specific YES/NO criterion by
an LLM judge. This supersedes the earlier 273-row GitHub snapshot
(``ekwinox117/multi-challenge``); the revision dropped 7 conversations and
rewrote 47 ``target_question`` criteria for better axis alignment and judge
accuracy, leaving every conversation body and ``pass_criteria`` unchanged.

The legacy GitHub ``benchmark_questions.jsonl`` (upper-case fields, list-of-dict
``CONVERSATION``) is still accepted so older snapshots and the unit tests keep
working; both sources normalise to the same internal record before validation.

The prepared JSONL is an immutable input snapshot for ``self_eval.py``. Every
row keeps the official conversation as the rollout ``messages`` (a multi-turn
history that always ends on a ``user`` turn, so the candidate model produces the
final assistant answer) and stores the judged ``axis``, ``target_question`` and
``pass_criteria`` under ``metadata`` so ``run_multichallenge_judge`` can
reproduce the official scoring exactly. MultiChallenge ships no gold answer, so
no ``reference`` is emitted.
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


REPOSITORY = "ScaleAI/MultiChallenge"
DEFAULT_REVISION = "main"
SOURCE_RELPATH = "data/test-00000-of-00001.parquet"
HF_RESOLVE_BASE = "https://huggingface.co/datasets/ScaleAI/MultiChallenge/resolve"
# Legacy 273-row GitHub snapshot, still readable via --source-file for reproduction.
LEGACY_REPOSITORY = "ekwinox117/multi-challenge"
LEGACY_RAW_BASE = "https://raw.githubusercontent.com/ekwinox117/multi-challenge"
LEGACY_SOURCE_RELPATH = "data/benchmark_questions.jsonl"

EXPECTED_ROWS = 266
VALID_AXES = {
    "INSTRUCTION_RETENTION",
    "INFERENCE_MEMORY",
    "RELIABLE_VERSION_EDITING",
    "SELF_COHERENCE",
}
VALID_CRITERIA = {"YES", "NO"}
VALID_ROLES = {"user", "assistant"}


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
    if source_path.suffix == ".parquet":
        url = f"{HF_RESOLVE_BASE}/{revision}/{SOURCE_RELPATH}"
    else:
        url = f"{LEGACY_RAW_BASE}/{revision}/{LEGACY_SOURCE_RELPATH}"
    data = fetch_bytes(url)
    temporary = source_path.with_suffix(source_path.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(source_path)


def _normalise_conversation(raw: Any, where: str) -> Any:
    """Return a list-of-dict conversation from either source layout.

    The GitHub JSONL stores ``CONVERSATION`` as a list of ``{role, content}``.
    The HuggingFace parquet stores it columnar as ``{role: [...], content: [...]}``
    (numpy arrays once read). Normalise the columnar form to list-of-dict;
    validation of roles/content/terminal-turn happens in validate_conversation.
    """
    if isinstance(raw, dict) and "role" in raw and "content" in raw:
        roles = list(raw["role"])
        contents = list(raw["content"])
        if len(roles) != len(contents):
            raise ValueError(f"{where}: conversation role/content length mismatch")
        return [{"role": r, "content": c} for r, c in zip(roles, contents)]
    return raw


def read_records(source_path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    """Read the source into a list of upper-case-keyed records.

    Returns the raw source bytes (for the manifest checksum) and the records,
    each shaped like the legacy JSONL row (``QUESTION_ID``, ``AXIS``,
    ``TARGET_QUESTION``, ``PASS_CRITERIA``, ``CONVERSATION``), so the single
    validation path below is identical for both sources.
    """
    source_bytes = source_path.read_bytes()
    if source_path.suffix == ".parquet":
        import pandas as pd  # local import: only the parquet path needs it

        frame = pd.read_parquet(source_path)
        expected = {"question_id", "axis", "conversation", "target_question", "pass_criteria"}
        missing = expected - set(frame.columns)
        if missing:
            raise ValueError(f"{source_path.name}: parquet missing columns {sorted(missing)}")
        records: list[dict[str, Any]] = []
        for position, item in enumerate(frame.to_dict("records"), start=1):
            where = f"{source_path.name}:row{position}"
            records.append({
                "QUESTION_ID": item.get("question_id"),
                "AXIS": item.get("axis"),
                "TARGET_QUESTION": item.get("target_question"),
                "PASS_CRITERIA": item.get("pass_criteria"),
                "CONVERSATION": _normalise_conversation(item.get("conversation"), where),
            })
        return source_bytes, records

    records = []
    for line_number, line in enumerate(source_bytes.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{source_path.name}:{line_number}: each line must be a JSON object")
        records.append(record)
    return source_bytes, records


def validate_conversation(conversation: Any, where: str) -> list[dict[str, str]]:
    if not isinstance(conversation, list) or not conversation:
        raise ValueError(f"{where}: CONVERSATION must be a non-empty array")
    messages: list[dict[str, str]] = []
    for index, message in enumerate(conversation):
        if not isinstance(message, dict):
            raise ValueError(f"{where}: CONVERSATION[{index}] must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in VALID_ROLES:
            raise ValueError(
                f"{where}: CONVERSATION[{index}].role must be one of {sorted(VALID_ROLES)}"
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{where}: CONVERSATION[{index}].content must be non-empty text")
        messages.append({"role": role, "content": content})
    if messages[-1]["role"] != "user":
        raise ValueError(
            f"{where}: CONVERSATION must end on a user turn so the candidate model answers"
        )
    return messages


def prepare(source_path: Path, output: Path, revision: str) -> dict[str, Any]:
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    manifest_path = output.with_suffix(".manifest.json")
    if manifest_path.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {manifest_path}")
    if not source_path.is_file():
        raise SystemExit(f"source file does not exist: {source_path} (use --download)")

    source_bytes, records = read_records(source_path)
    source_sha256 = sha256_bytes(source_bytes)

    seen: set[str] = set()
    axis_counts: dict[str, int] = {axis: 0 for axis in VALID_AXES}
    criteria_counts: dict[str, int] = {value: 0 for value in VALID_CRITERIA}
    rows = 0

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output.name + ".", suffix=".part", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for index, record in enumerate(records, start=1):
                where = f"{source_path.name}:record {index}"
                if not isinstance(record, dict):
                    raise ValueError(f"{where}: each record must be an object")

                item_id = require_text(record, "QUESTION_ID", where)
                if item_id in seen:
                    raise ValueError(f"{where}: duplicate QUESTION_ID {item_id!r}")
                seen.add(item_id)

                axis = require_text(record, "AXIS", where)
                if axis not in VALID_AXES:
                    raise ValueError(f"{where}: AXIS must be one of {sorted(VALID_AXES)}")
                target_question = require_text(record, "TARGET_QUESTION", where)
                pass_criteria = require_text(record, "PASS_CRITERIA", where)
                if pass_criteria not in VALID_CRITERIA:
                    raise ValueError(
                        f"{where}: PASS_CRITERIA must be one of {sorted(VALID_CRITERIA)}"
                    )
                messages = validate_conversation(record.get("CONVERSATION"), where)

                row = {
                    "id": item_id,
                    "messages": messages,
                    "metadata": {
                        "axis": axis,
                        "target_question": target_question,
                        "pass_criteria": pass_criteria,
                        "turns": len(messages),
                    },
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows += 1
                axis_counts[axis] += 1
                criteria_counts[pass_criteria] += 1
        Path(temporary_name).replace(output)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise

    if rows != EXPECTED_ROWS:
        output.unlink(missing_ok=True)
        raise ValueError(f"expected {EXPECTED_ROWS} rows, prepared {rows}")

    output_sha256 = sha256_bytes(output.read_bytes())
    is_parquet = source_path.suffix == ".parquet"
    manifest = {
        "schema_version": "1.0",
        "dataset": "MultiChallenge",
        "repository": REPOSITORY if is_parquet else LEGACY_REPOSITORY,
        "revision": revision,
        "license": "cc-by-4.0" if is_parquet else "see upstream repository",
        "source_relpath": SOURCE_RELPATH if is_parquet else LEGACY_SOURCE_RELPATH,
        "source_format": "parquet" if is_parquet else "jsonl",
        "source_sha256": source_sha256,
        "rows": rows,
        "axis": axis_counts,
        "pass_criteria": criteria_counts,
        "output": str(output.resolve()),
        "output_sha256": output_sha256,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        key: manifest[key]
        for key in ("output", "rows", "axis", "pass_criteria", "output_sha256", "source_sha256")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", type=Path, required=True,
                        help="Path to the source benchmark: a .parquet (new ScaleAI/MultiChallenge "
                             "HF release, 266 rows) or the legacy benchmark_questions.jsonl (273 rows). "
                             "Downloaded here with --download.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Path for the prepared immutable JSONL snapshot")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--download", action="store_true",
                        help="Download the source if --source-file is absent: the HF parquet when the "
                             "path ends in .parquet, else the legacy GitHub JSONL")
    args = parser.parse_args()
    if args.download:
        download_source(args.source_file, args.revision)
    print(json.dumps(prepare(args.source_file, args.output, args.revision), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

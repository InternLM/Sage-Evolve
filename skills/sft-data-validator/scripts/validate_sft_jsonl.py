#!/usr/bin/env python3
"""Minimal, zero-dependency JSONL structural validator for SFT datasets.

Built-in checks intentionally cover only basic JSON / JSONL structure:
  1. File exists, is non-empty, and is valid UTF-8.
  2. Each line parses as a JSON object (dict).
  3. Unless ``--json-only`` is set, each object has a non-empty ``messages``
     list whose items are JSON objects containing a non-empty string ``role``
     and a ``content`` (or ``tool_calls``) field.

Domain-specific rules (role alternation, ``reasoning_content`` / ``<think>``
tags, ``loss`` mask policies, tool-call schemas, multimodal blocks, length
limits, deduplication, etc.) are intentionally left extensible via
``--custom-validator path/to/rules.py`` (see ``custom_rules.example.py``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

CustomValidatorFn = Callable[[dict[str, Any]], str | None]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_custom_validator(path: Path) -> CustomValidatorFn:
    """Load a user-defined ``validate_record(record) -> str | None`` hook."""
    if not path.is_file():
        raise FileNotFoundError(f"custom validator not found: {path}")
    spec = importlib.util.spec_from_file_location("sft_custom_validator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load custom validator module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "validate_record", None)
    if not callable(fn):
        raise AttributeError(
            f"{path} must define a callable validate_record(record: dict) -> str | None"
        )
    return fn


def validate_basic_structure(record: Any, *, json_only: bool = False) -> str | None:
    """Validate minimal JSON object and optional ``messages`` list structure."""
    if not isinstance(record, dict):
        return "record_not_json_object"
    if json_only:
        return None

    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return "missing_or_empty_messages"

    for msg in messages:
        if not isinstance(msg, dict):
            return "message_not_json_object"
        role = msg.get("role")
        if not isinstance(role, str) or not role.strip():
            return "message_missing_role"
        if "content" not in msg and "tool_calls" not in msg:
            return "message_missing_content"
    return None


def validate_record(
    record: Any,
    *,
    json_only: bool = False,
    custom_fn: CustomValidatorFn | None = None,
) -> str | None:
    """Run built-in structural validation followed by an optional custom hook."""
    err = validate_basic_structure(record, json_only=json_only)
    if err is not None:
        return err
    if custom_fn is not None:
        custom_err = custom_fn(record)
        if custom_err:
            return str(custom_err)
    return None


def validate_file(
    input_path: Path,
    output_dir: Path,
    *,
    json_only: bool = False,
    custom_fn: CustomValidatorFn | None = None,
) -> dict[str, Any]:
    """Validate one JSONL file and write rejected lines (if any)."""
    result: dict[str, Any] = {
        "input_file": str(input_path),
        "exists": input_path.is_file(),
        "sha256": None,
        "total_rows": 0,
        "valid_rows": 0,
        "invalid_rows": 0,
        "invalid_json_rows": 0,
        "reason_counts": {},
        "rejected_file": None,
        "status": "blocked",
    }
    if not input_path.is_file():
        result["reason_counts"] = {"file_not_found": 1}
        return result

    result["sha256"] = sha256_file(input_path)
    reasons: Counter[str] = Counter()
    rejected_entries: list[dict[str, Any]] = []

    try:
        with input_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                result["total_rows"] += 1
                stripped = raw_line.strip()
                if not stripped:
                    reason = "empty_line"
                    result["invalid_rows"] += 1
                    result["invalid_json_rows"] += 1
                    reasons[reason] += 1
                    rejected_entries.append({"line": line_no, "reason": reason, "raw": raw_line})
                    continue

                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    reason = "invalid_json"
                    result["invalid_rows"] += 1
                    result["invalid_json_rows"] += 1
                    reasons[reason] += 1
                    rejected_entries.append({"line": line_no, "reason": reason, "raw": raw_line})
                    continue

                err = validate_record(parsed, json_only=json_only, custom_fn=custom_fn)
                if err is not None:
                    result["invalid_rows"] += 1
                    reasons[err] += 1
                    rejected_entries.append({"line": line_no, "reason": err, "raw": raw_line})
                else:
                    result["valid_rows"] += 1
    except UnicodeDecodeError:
        result["invalid_rows"] += 1
        reasons["invalid_utf8"] += 1

    if result["total_rows"] == 0:
        reasons["empty_file"] += 1

    if rejected_entries:
        rejected_dir = output_dir / "rejected"
        rejected_dir.mkdir(parents=True, exist_ok=True)
        rejected_path = rejected_dir / f"{input_path.stem}.rejected.jsonl"
        with rejected_path.open("w", encoding="utf-8") as out:
            for entry in rejected_entries:
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
        result["rejected_file"] = str(rejected_path)

    result["reason_counts"] = dict(sorted(reasons.items()))
    ok = (
        result["total_rows"] > 0
        and result["invalid_rows"] == 0
        and result["valid_rows"] == result["total_rows"]
        and not reasons
    )
    result["status"] = "pass" if ok else "blocked"
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal JSONL structural validator for SFT datasets (extensible via --custom-validator)."
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        help="Input JSONL file path (may be passed multiple times).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Fresh output directory for validation_record.json and rejected/ artifacts.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Only check UTF-8 and valid JSON object per line (skip basic 'messages' structure check).",
    )
    parser.add_argument(
        "--custom-validator",
        default=None,
        help="Optional Python file defining validate_record(record: dict) -> str | None for custom rules.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_paths = [Path(p).expanduser().resolve() for p in args.inputs]
    output_dir = Path(args.output_dir).expanduser().resolve()
    for path in input_paths:
        if output_dir == path or output_dir == path.parent and output_dir.is_file():
            parser.error(f"--output-dir must not overwrite input path: {path}")

    custom_path: Path | None = None
    custom_fn: CustomValidatorFn | None = None
    if args.custom_validator:
        custom_path = Path(args.custom_validator).expanduser().resolve()
        custom_fn = load_custom_validator(custom_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    file_results = [
        validate_file(
            path,
            output_dir,
            json_only=args.json_only,
            custom_fn=custom_fn,
        )
        for path in input_paths
    ]

    total_rows = sum(r["total_rows"] for r in file_results)
    valid_rows = sum(r["valid_rows"] for r in file_results)
    invalid_rows = sum(r["invalid_rows"] for r in file_results)
    invalid_json_rows = sum(r["invalid_json_rows"] for r in file_results)
    failed_files = sum(1 for r in file_results if r["status"] != "pass")
    verdict = "pass" if (file_results and failed_files == 0 and total_rows > 0) else "blocked"

    record = {
        "validator": "sage-evolve/sft-data-validator (minimal)",
        "generated_at": utc_now(),
        "mode": "json_only" if args.json_only else "jsonl_messages",
        "custom_validator": str(custom_path) if custom_path else None,
        "verdict": verdict,
        "summary": {
            "total_files": len(file_results),
            "failed_files": failed_files,
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "invalid_rows": invalid_rows,
            "invalid_json_rows": invalid_json_rows,
        },
        "files": file_results,
    }
    record_path = output_dir / "validation_record.json"
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "verdict": verdict,
                "validation_record": str(record_path),
                **record["summary"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

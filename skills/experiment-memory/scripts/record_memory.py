#!/usr/bin/env python3
"""Append a redacted, evidence-backed entry to an experiment memory ledger."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any


SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SECRET_KEY = re.compile(
    r"(^|_)(token|password|passwd|secret|authorization|api_key|access_key|credential)s?($|_)",
    re.IGNORECASE,
)
SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._-]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{12,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}"),
)


def redact_text(value: str) -> str:
    result = value
    for pattern in SECRET_PATTERNS:
        if pattern.groups:
            result = pattern.sub(r"\1<redacted>", result)
        else:
            result = pattern.sub("<redacted>", result)
    return result


def redact(value: Any, key: str | None = None) -> Any:
    if key and SECRET_KEY.search(key):
        return "<redacted>"
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def json_object(value: str) -> dict[str, Any]:
    if value.startswith("@"):
        payload = json.loads(Path(value[1:]).read_text(encoding="utf-8"))
    else:
        payload = json.loads(value)
    if not isinstance(payload, dict):
        raise argparse.ArgumentTypeError("JSON value must be an object")
    return payload


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def validate_id(value: str, label: str) -> str:
    if not SAFE_ID.fullmatch(value):
        raise SystemExit(f"invalid {label}: {value!r}")
    return value


def read_locked(handle: Any, path: Path) -> list[dict[str, Any]]:
    handle.seek(0)
    entries: list[dict[str, Any]] = []
    for line_number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}")
        if not isinstance(entry, dict):
            raise SystemExit(f"memory entry is not an object at {path}:{line_number}")
        entries.append(entry)
    return entries


def known_experiments(path: Path) -> set[str]:
    if not path.is_file():
        raise SystemExit(
            f"experiment lineage ledger not found: {path}; record the root experiment first"
        )
    known: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(event, dict) or not event.get("experiment_id"):
                raise SystemExit(f"invalid experiment event at {path}:{line_number}")
            known.add(str(event["experiment_id"]))
    return known


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--iteration", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument(
        "--type",
        required=True,
        choices=("observation", "hypothesis", "decision", "conclusion", "lesson", "negative_result", "constraint", "open_question"),
    )
    parser.add_argument(
        "--status",
        required=True,
        choices=("active", "testing", "supported", "refuted", "superseded", "open"),
    )
    parser.add_argument("--confidence", required=True, choices=("low", "medium", "high"))
    parser.add_argument("--statement", required=True)
    parser.add_argument("--evidence", action="append", required=True)
    parser.add_argument("--scope-json", type=json_object, default={})
    parser.add_argument("--metrics-json", type=json_object, default={})
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--related-memory", action="append", default=[])
    parser.add_argument("--supersedes", action="append", default=[])
    parser.add_argument("--memory-id")
    parser.add_argument("--created-at")
    args = parser.parse_args()

    iteration = validate_id(args.iteration, "iteration")
    experiment_id = validate_id(args.experiment_id, "experiment id")
    memory_id = validate_id(args.memory_id or f"mem-{uuid.uuid4().hex}", "memory id")
    for related in args.related_memory + args.supersedes:
        validate_id(related, "related memory id")

    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    experiment_ledger = root / "memory" / "experiments.jsonl"
    if experiment_id not in known_experiments(experiment_ledger):
        raise SystemExit(f"unknown experiment_id: {experiment_id}")
    path = root / "memory" / "memory.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = redact(
        {
            "schema_version": "1.1",
            "memory_id": memory_id,
            "created_at": args.created_at or utc_now(),
            "campaign_id": root.name,
            "iteration": iteration,
            "experiment_id": experiment_id,
            "type": args.type,
            "statement": args.statement,
            "status": args.status,
            "confidence": args.confidence,
            "scope": args.scope_json,
            "evidence": args.evidence,
            "metrics": args.metrics_json,
            "tags": sorted(set(args.tag)),
            "related_memory": sorted(set(args.related_memory)),
            "supersedes": sorted(set(args.supersedes)),
        }
    )

    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        entries = read_locked(handle, path)
        known_ids = {str(item.get("memory_id")) for item in entries}
        if memory_id in known_ids:
            raise SystemExit(f"duplicate memory_id: {memory_id}")
        missing = sorted(set(args.supersedes) - known_ids)
        if missing:
            raise SystemExit(f"cannot supersede unknown memory IDs: {', '.join(missing)}")
        handle.seek(0, os.SEEK_END)
        handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    print(json.dumps({"memory_id": memory_id, "ledger": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

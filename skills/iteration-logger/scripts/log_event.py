#!/usr/bin/env python3
"""Append a redacted event to campaign and iteration JSONL logs."""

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


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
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
        raise argparse.ArgumentTypeError("details JSON must be an object")
    return payload


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def validate_name(value: str, label: str) -> str:
    if not SAFE_NAME.fullmatch(value):
        raise SystemExit(f"invalid {label}: {value!r}")
    return value


def append_locked(path: Path, event: dict[str, Any], reject_duplicate: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        if reject_duplicate:
            handle.seek(0)
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}")
                if existing.get("event_id") == event["event_id"]:
                    raise SystemExit(f"duplicate event_id: {event['event_id']}")
        handle.seek(0, os.SEEK_END)
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--iteration", required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--event-type", required=True)
    parser.add_argument(
        "--status",
        required=True,
        choices=("started", "running", "waiting", "succeeded", "failed", "blocked", "skipped", "info"),
    )
    parser.add_argument("--message", required=True)
    parser.add_argument("--source", default="agent")
    parser.add_argument("--job-id")
    parser.add_argument("--parent-event-id")
    parser.add_argument("--event-id", default=None)
    parser.add_argument("--timestamp")
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument("--details-json", type=json_object, default={})
    args = parser.parse_args()

    iteration = validate_name(args.iteration, "iteration")
    phase = validate_name(args.phase, "phase")
    event_type = validate_name(args.event_type, "event type")
    event_id = validate_name(args.event_id or f"evt-{uuid.uuid4().hex}", "event id")

    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    event = redact(
        {
            "schema_version": "1.0",
            "event_id": event_id,
            "timestamp": args.timestamp or utc_now(),
            "campaign_id": root.name,
            "iteration": iteration,
            "phase": phase,
            "event_type": event_type,
            "status": args.status,
            "message": args.message,
            "source": args.source,
            "job_id": args.job_id,
            "parent_event_id": args.parent_event_id,
            "artifacts": args.artifact,
            "details": args.details_json,
        }
    )

    global_log = root / "logs" / "events.jsonl"
    iteration_log = root / "logs" / "iterations" / f"{iteration}.jsonl"
    append_locked(global_log, event, reject_duplicate=True)
    append_locked(iteration_log, event, reject_duplicate=False)
    print(json.dumps({"event_id": event_id, "global_log": str(global_log), "iteration_log": str(iteration_log)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Render an iteration timeline from the append-only campaign event log."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
from typing import Any


def read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}")
            if not isinstance(event, dict):
                raise SystemExit(f"event is not an object at {path}:{line_number}")
            events.append(event)
    return events


def cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--iteration")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.campaign_root.expanduser().resolve()
    event_path = root / "logs" / "events.jsonl"
    if not event_path.is_file():
        raise SystemExit(f"event log not found: {event_path}")
    events = read_events(event_path)
    if args.iteration:
        events = [event for event in events if event.get("iteration") == args.iteration]
    events.sort(key=lambda event: (str(event.get("timestamp", "")), str(event.get("event_id", ""))))
    if not events:
        raise SystemExit("no matching events")

    status_counts = collections.Counter(str(event.get("status", "unknown")) for event in events)
    phase_counts = collections.Counter(str(event.get("phase", "unknown")) for event in events)
    last = events[-1]
    title = f"Iteration Timeline: {args.iteration}" if args.iteration else f"Campaign Timeline: {root.name}"
    lines = [
        f"# {title}",
        "",
        f"- Event log: `{event_path}`",
        f"- Event count: {len(events)}",
        f"- Latest event: `{last.get('event_type')}` / `{last.get('status')}` at `{last.get('timestamp')}`",
        f"- Status counts: {', '.join(f'{k}={v}' for k, v in sorted(status_counts.items()))}",
        f"- Phase counts: {', '.join(f'{k}={v}' for k, v in sorted(phase_counts.items()))}",
        "",
        "| Time (UTC) | Iteration | Phase | Event | Status | Job | Message | Artifacts |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for event in events:
        artifacts = "<br>".join(f"`{cell(path)}`" for path in event.get("artifacts", []))
        lines.append(
            "| "
            + " | ".join(
                cell(value)
                for value in (
                    event.get("timestamp"),
                    event.get("iteration"),
                    event.get("phase"),
                    event.get("event_type"),
                    event.get("status"),
                    event.get("job_id"),
                    event.get("message"),
                    artifacts,
                )
            )
            + " |"
        )

    output = args.output
    if output is None:
        name = f"{args.iteration}.md" if args.iteration else "timeline.md"
        output = root / "logs" / "iterations" / name if args.iteration else root / "logs" / name
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

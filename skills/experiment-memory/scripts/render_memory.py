#!/usr/bin/env python3
"""Render current experiment memory from its append-only JSONL ledger."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
from typing import Any


TYPE_ORDER = (
    "constraint",
    "observation",
    "hypothesis",
    "decision",
    "conclusion",
    "lesson",
    "negative_result",
    "open_question",
)


def read_entries(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}")
            if not isinstance(entry, dict):
                raise SystemExit(f"entry is not an object at {path}:{line_number}")
            entries.append(entry)
    return entries


def clean(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-history", action="store_true")
    args = parser.parse_args()

    root = args.campaign_root.expanduser().resolve()
    ledger = root / "memory" / "memory.jsonl"
    if not ledger.is_file():
        raise SystemExit(f"memory ledger not found: {ledger}")
    entries = read_entries(ledger)
    if not entries:
        raise SystemExit("memory ledger is empty")

    superseded = {
        str(memory_id)
        for entry in entries
        for memory_id in entry.get("supersedes", [])
    }
    current: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    for entry in entries:
        entry = dict(entry)
        if str(entry.get("memory_id")) in superseded:
            entry["effective_status"] = "superseded"
            history.append(entry)
        elif entry.get("status") in {"refuted", "superseded"}:
            entry["effective_status"] = entry.get("status")
            history.append(entry)
        else:
            entry["effective_status"] = entry.get("status")
            current.append(entry)

    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for entry in current:
        groups[str(entry.get("type", "other"))].append(entry)
    lines = [
        f"# Experiment Memory: {root.name}",
        "",
        f"- Ledger: `{ledger}`",
        f"- Current entries: {len(current)}",
        f"- Historical/refuted entries: {len(history)}",
        "",
    ]
    ordered_types = list(TYPE_ORDER) + sorted(set(groups) - set(TYPE_ORDER))
    for memory_type in ordered_types:
        typed = groups.get(memory_type, [])
        if not typed:
            continue
        lines.extend(
            [
                f"## {memory_type.replace('_', ' ').title()}",
                "",
                "| ID | Experiment | Iteration | Status | Confidence | Statement | Evidence |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for entry in sorted(typed, key=lambda item: str(item.get("created_at", ""))):
            evidence = "<br>".join(f"`{clean(path)}`" for path in entry.get("evidence", []))
            lines.append(
                "| "
                + " | ".join(
                    clean(value)
                    for value in (
                        entry.get("memory_id"),
                        entry.get("experiment_id", entry.get("iteration")),
                        entry.get("iteration"),
                        entry.get("effective_status"),
                        entry.get("confidence"),
                        entry.get("statement"),
                        evidence,
                    )
                )
                + " |"
            )
        lines.append("")

    if args.include_history and history:
        lines.extend(
            [
                "## Superseded And Refuted History",
                "",
                "| ID | Experiment | Iteration | Status | Statement |",
                "|---|---|---|---|---|",
            ]
        )
        for entry in sorted(history, key=lambda item: str(item.get("created_at", ""))):
            lines.append(
                "| "
                + " | ".join(
                    clean(value)
                    for value in (
                        entry.get("memory_id"),
                        entry.get("experiment_id", entry.get("iteration")),
                        entry.get("iteration"),
                        entry.get("effective_status"),
                        entry.get("statement"),
                    )
                )
                + " |"
            )
        lines.append("")

    output = (args.output or (root / "memory" / "index.md")).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

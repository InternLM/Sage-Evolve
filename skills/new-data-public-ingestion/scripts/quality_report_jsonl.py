#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from manifest_utils import file_entry, make_manifest, write_manifest


def get_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def stable_hash(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="JSONL file to profile.")
    p.add_argument("--required-fields", nargs="+", default=["messages"])
    p.add_argument("--text-fields", nargs="+", default=["messages"])
    p.add_argument("--report-md", required=True)
    p.add_argument("--manifest", default=None, help="Defaults to <report-md>.manifest.json")
    p.add_argument("--max-examples", type=int, default=20)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    row_count = 0
    invalid_json = 0
    missing_required: Counter[str] = Counter()
    empty_text: Counter[str] = Counter()
    lengths: dict[str, list[int]] = {field: [] for field in args.text_fields}
    content_hashes: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    with input_path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid_json += 1
                if len(examples) < args.max_examples:
                    examples.append({"row_idx": idx, "reason": "invalid_json", "message": str(exc)})
                continue
            row_count += 1
            content_hashes[stable_hash(row)] += 1
            source = row.get("source") or get_path(row, "metadata.source")
            if source:
                sources[str(source)] += 1
            for field in args.required_fields:
                value = get_path(row, field)
                if value is None:
                    missing_required[field] += 1
                    if len(examples) < args.max_examples:
                        examples.append({"row_idx": idx, "reason": "missing_required", "field": field})
            for field in args.text_fields:
                value = get_path(row, field)
                if value is None:
                    continue
                text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
                stripped = text.strip()
                if not stripped:
                    empty_text[field] += 1
                    if len(examples) < args.max_examples:
                        examples.append({"row_idx": idx, "reason": "empty_text", "field": field})
                lengths[field].append(len(stripped))

    duplicate_rows = sum(count - 1 for count in content_hashes.values() if count > 1)
    risks = []
    if invalid_json:
        risks.append({"level": "high", "type": "invalid_jsonl", "message": f"{invalid_json} lines could not be parsed."})
    if missing_required:
        risks.append({"level": "high", "type": "missing_required_fields", "message": dict(missing_required)})
    if empty_text:
        risks.append({"level": "medium", "type": "empty_text_fields", "message": dict(empty_text)})
    if duplicate_rows:
        risks.append({"level": "medium", "type": "duplicate_sft_rows", "message": f"{duplicate_rows} duplicate rows by full-row hash."})

    length_stats = {}
    for field, values in lengths.items():
        if values:
            sorted_values = sorted(values)
            length_stats[field] = {
                "min": sorted_values[0],
                "mean": round(mean(sorted_values), 2),
                "p95": sorted_values[int(0.95 * (len(sorted_values) - 1))],
                "max": sorted_values[-1],
            }
        else:
            length_stats[field] = {"min": None, "mean": None, "p95": None, "max": None}

    report_lines = [
        "# Quality Report",
        "",
        f"- Input: `{input_path}`",
        f"- Rows parsed: {row_count}",
        f"- Invalid JSON lines: {invalid_json}",
        f"- Duplicate SFT rows: {duplicate_rows}",
        f"- Missing required fields: {dict(missing_required)}",
        f"- Empty text fields: {dict(empty_text)}",
        f"- Sources: {dict(sources.most_common(20))}",
        "",
        "## Length Stats",
        "",
    ]
    for field, stats in length_stats.items():
        report_lines.append(f"- `{field}`: min={stats['min']} mean={stats['mean']} p95={stats['p95']} max={stats['max']}")
    report_lines += ["", "## Examples", ""]
    if examples:
        for example in examples:
            report_lines.append(f"- `{json.dumps(example, ensure_ascii=False)}`")
    else:
        report_lines.append("- No issue examples captured.")
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    manifest_path = Path(args.manifest) if args.manifest else report_path.with_suffix(report_path.suffix + ".manifest.json")
    manifest = make_manifest(
        artifact_type="profile",
        script="scripts/quality_report_jsonl.py",
        source={"platform": "local", "id": str(input_path)},
        inputs=[file_entry(input_path, "jsonl")],
        outputs=[file_entry(report_path, "quality_report")],
        metrics={
            "row_count": row_count,
            "invalid_json_lines": invalid_json,
            "duplicate_row_count": duplicate_rows,
            "missing_required": dict(missing_required),
            "empty_text": dict(empty_text),
            "length_stats": length_stats,
        },
        risks=risks,
    )
    write_manifest(manifest, manifest_path)
    print(json.dumps({"input": str(input_path), "rows": row_count, "report": str(report_path), "risks": len(risks)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

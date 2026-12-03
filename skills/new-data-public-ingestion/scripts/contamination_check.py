#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from manifest_utils import file_entry, make_manifest


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def get_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def collect_text(obj: dict[str, Any], fields: list[str]) -> str:
    values = []
    for field in fields:
        value = get_path(obj, field)
        if value is None:
            continue
        if isinstance(value, str):
            values.append(value)
        else:
            values.append(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return "\n".join(values)


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            yield idx, json.loads(line)


def ngrams(text: str, n: int) -> set[str]:
    toks = normalize_text(text).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--protected", required=True, help="Protected benchmark JSONL")
    p.add_argument("--candidate", required=True, help="Candidate training JSONL")
    p.add_argument("--protected-fields", nargs="+", required=True)
    p.add_argument("--candidate-fields", nargs="+", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--output-md", required=True)
    p.add_argument("--ngram", type=int, default=13)
    p.add_argument("--max-examples", type=int, default=50)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    protected_path = Path(args.protected)
    candidate_path = Path(args.candidate)

    protected_hashes: dict[str, list[dict[str, Any]]] = {}
    protected_ngrams: dict[str, list[int]] = {}
    protected_count = 0
    for idx, row in iter_jsonl(protected_path):
        text = collect_text(row, args.protected_fields)
        if not text.strip():
            continue
        protected_count += 1
        h = text_hash(text)
        protected_hashes.setdefault(h, []).append({"row_idx": idx})
        for ng in ngrams(text, args.ngram):
            protected_ngrams.setdefault(ng, []).append(idx)

    exact_matches = []
    ngram_matches = []
    candidate_count = 0
    empty_candidate = 0
    for idx, row in iter_jsonl(candidate_path):
        text = collect_text(row, args.candidate_fields)
        if not text.strip():
            empty_candidate += 1
            continue
        candidate_count += 1
        h = text_hash(text)
        if h in protected_hashes:
            exact_matches.append(
                {
                    "candidate_row_idx": idx,
                    "protected_rows": protected_hashes[h][: args.max_examples],
                    "candidate_text_head": text[:300],
                }
            )
        if args.ngram > 0:
            hits = Counter()
            for ng in ngrams(text, args.ngram):
                for protected_idx in protected_ngrams.get(ng, []):
                    hits[protected_idx] += 1
            if hits:
                protected_idx, overlap_count = hits.most_common(1)[0]
                ngram_matches.append(
                    {
                        "candidate_row_idx": idx,
                        "protected_row_idx": protected_idx,
                        "overlap_ngram_count": overlap_count,
                        "candidate_text_head": text[:300],
                    }
                )

    report = {
        **make_manifest(
            artifact_type="contamination",
            script="scripts/contamination_check.py",
            source={"platform": "local", "id": str(candidate_path)},
            inputs=[
                file_entry(protected_path, "protected_jsonl"),
                file_entry(candidate_path, "candidate_jsonl"),
            ],
            outputs=[],
            metrics={
                "protected_count": protected_count,
                "candidate_count": candidate_count,
                "empty_candidate_text": empty_candidate,
                "exact_match_count": len(exact_matches),
                "ngram": args.ngram,
                "ngram_match_count": len(ngram_matches),
            },
            risks=[
                {
                    "level": "high",
                    "type": "benchmark_contamination",
                    "message": f"{len(exact_matches)} exact matches and {len(ngram_matches)} n-gram overlap matches found.",
                }
            ]
            if exact_matches or ngram_matches
            else [],
        ),
        "protected": str(protected_path),
        "candidate": str(candidate_path),
        "protected_fields": args.protected_fields,
        "candidate_fields": args.candidate_fields,
        "protected_count": protected_count,
        "candidate_count": candidate_count,
        "empty_candidate_text": empty_candidate,
        "exact_match_count": len(exact_matches),
        "ngram": args.ngram,
        "ngram_match_count": len(ngram_matches),
        "exact_examples": exact_matches[: args.max_examples],
        "ngram_examples": ngram_matches[: args.max_examples],
    }

    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(
        "\n".join(
            [
                "# Contamination Report",
                "",
                f"- Protected: `{protected_path}`",
                f"- Candidate: `{candidate_path}`",
                f"- Protected rows with text: {protected_count}",
                f"- Candidate rows with text: {candidate_count}",
                f"- Empty candidate text rows: {empty_candidate}",
                f"- Exact normalized text matches: {len(exact_matches)}",
                f"- {args.ngram}-gram overlap matches: {len(ngram_matches)}",
                "",
                "Review the JSON report for row-level examples.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({k: report[k] for k in ["protected_count", "candidate_count", "exact_match_count", "ngram_match_count"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

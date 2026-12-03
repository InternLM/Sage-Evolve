#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from manifest_utils import file_entry, make_manifest, write_manifest
from sft_conversion import (
    AtomicJsonlWriter,
    TEXT_DATA_FORMAT_TYPE,
    make_text_sft_record,
    require_new_manifest,
    require_nonempty_text,
    stable_hash,
)


def gsm8k(row: dict[str, Any], meta: dict[str, Any], row_id: str) -> dict[str, Any]:
    question = require_nonempty_text(row.get("question"), "question")
    answer = require_nonempty_text(row.get("answer"), "answer")
    if "####" in answer:
        reasoning, final_answer = answer.rsplit("####", 1)
        reasoning = reasoning.strip() or None
        final_answer = require_nonempty_text(final_answer, "answer after ####")
    else:
        reasoning = None
        final_answer = answer
    return make_text_sft_record(
        user_content=(
            "Solve the following math word problem. Give the final answer.\n\n"
            f"{question}"
        ),
        assistant_content=final_answer,
        reasoning_content=reasoning,
        source=str(meta["source"]),
        metadata={
            **meta,
            "row_id": row_id,
            "raw_fields": {"question": question},
            "content_sha256": stable_hash(row),
        },
        ground_truth=final_answer,
    )


def flatten_hotpot_context(context: dict[str, Any]) -> str:
    titles = context.get("title") or []
    sentences = context.get("sentences") or []
    blocks = []
    for title, sent_list in zip(titles, sentences):
        text = " ".join(str(s).strip() for s in sent_list if str(s).strip())
        blocks.append(f"{title}: {text}")
    return "\n".join(blocks)


def hotpotqa(row: dict[str, Any], meta: dict[str, Any], row_id: str) -> dict[str, Any]:
    question = require_nonempty_text(row.get("question"), "question")
    answer = require_nonempty_text(row.get("answer"), "answer")
    context = flatten_hotpot_context(row.get("context") or {})
    user_content = require_nonempty_text(
        f"Answer the question using the provided context.\n\nQuestion: {question}\nContext:\n{context}",
        "HotpotQA prompt",
    )
    return make_text_sft_record(
        user_content=user_content,
        assistant_content=answer,
        reasoning_content=None,
        source=str(meta["source"]),
        metadata={
            **meta,
            "row_id": row_id,
            "raw_fields": {"question": question},
            "source_id": row.get("id"),
            "type": row.get("type"),
            "level": row.get("level"),
            "supporting_facts": row.get("supporting_facts"),
            "content_sha256": stable_hash(row),
        },
        ground_truth=answer,
    )


TEMPLATES = {
    "gsm8k": gsm8k,
    "hotpotqa": hotpotqa,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", nargs="+", required=True, help="One or more parquet files")
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument("--template", choices=sorted(TEMPLATES), required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--license", default=None)
    p.add_argument("--train-allowed", default="review", choices=["true", "false", "review"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--manifest", default=None, help="Manifest path. Defaults to <output>.manifest.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    out = Path(args.output)
    manifest_path = Path(args.manifest) if args.manifest else out.with_suffix(out.suffix + ".manifest.json")
    require_new_manifest(manifest_path)
    meta = {
        "source": args.source,
        "revision": args.revision,
        "config": args.config,
        "split": args.split,
        "license": args.license,
        "train_allowed": args.train_allowed,
    }
    meta = {k: v for k, v in meta.items() if v is not None}
    convert = TEMPLATES[args.template]

    count = 0
    limited = False
    with AtomicJsonlWriter(out) as writer:
        for input_idx, input_path in enumerate(args.input):
            pf = pq.ParquetFile(input_path)
            local_idx = 0
            for batch in pf.iter_batches():
                for row in batch.to_pylist():
                    if args.limit is not None and count >= args.limit:
                        limited = True
                        break
                    row_id = f"{input_idx}:{local_idx}"
                    writer.write(convert(row, meta, row_id))
                    count += 1
                    local_idx += 1
                if limited:
                    break
            if limited:
                break
    if count == 0:
        out.unlink(missing_ok=True)
        raise ValueError("conversion produced zero SFT records")
    manifest = make_manifest(
        artifact_type="normalization",
        script="scripts/parquet_to_jsonl.py",
        source={
            "platform": "mixed",
            "id": args.source,
            "revision": args.revision,
            "config": args.config,
            "split": args.split,
            "license": args.license,
        },
        inputs=[file_entry(p, "raw_parquet") for p in args.input],
        outputs=[file_entry(out, "sft_jsonl")],
        metrics={
            "processed_row_count": count,
            "row_count": count,
            "skipped_row_count": 0,
            "error_row_count": 0,
            "template": args.template,
            "data_format_type": TEXT_DATA_FORMAT_TYPE,
            "limited": limited,
        },
        policy={"train_allowed": args.train_allowed, "direct_sft_materialization": True},
    )
    write_manifest(manifest, manifest_path)
    print(json.dumps({"output": str(out), "rows": count, "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

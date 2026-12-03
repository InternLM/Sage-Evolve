#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.io import arff

from manifest_utils import file_entry, make_manifest, write_manifest
from sft_conversion import (
    AtomicJsonlWriter,
    TEXT_DATA_FORMAT_TYPE,
    make_text_sft_record,
    optional_reasoning,
    require_new_manifest,
    require_nonempty_text,
    stable_hash,
)


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".arff":
        data, meta = arff.loadarff(path)
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)
        return df
    raise ValueError(f"unsupported table format: {path}")


def clean_value(value: Any) -> Any:
    if value is None:
        return None
    if pd.api.types.is_scalar(value) and bool(pd.isna(value)):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def row_to_record(
    row: dict[str, Any],
    *,
    row_idx: Any,
    source: str,
    target_column: str,
    reasoning_column: str | None,
    prompt_column: str | None,
    instruction: str | None,
    train_allowed: str | None,
) -> dict[str, Any]:
    cleaned = {k: clean_value(v) for k, v in row.items()}
    output_value = cleaned.get(target_column)
    if output_value is None:
        raise ValueError(f"{target_column} must not be null")
    if isinstance(output_value, str):
        output = output_value
    else:
        output = json.dumps(output_value, ensure_ascii=False, sort_keys=True, default=str)
    output = require_nonempty_text(output, target_column)
    reasoning = optional_reasoning(cleaned.get(reasoning_column), reasoning_column) if reasoning_column else None
    excluded = {target_column}
    if reasoning_column:
        excluded.add(reasoning_column)
    if prompt_column:
        excluded.add(prompt_column)
    context = {k: v for k, v in cleaned.items() if k not in excluded}
    instruction = instruction or f"Predict `{target_column}` from the provided record."
    prompt_parts = [instruction]
    if prompt_column:
        prompt_parts.append(require_nonempty_text(cleaned.get(prompt_column), prompt_column))
    if context:
        prompt_parts.append("Context:\n" + json.dumps(context, ensure_ascii=False, sort_keys=True, default=str))
    return make_text_sft_record(
        user_content="\n\n".join(prompt_parts),
        assistant_content=output,
        reasoning_content=reasoning,
        source=source,
        metadata={
            "source": source,
            "row_id": str(row_idx),
            "target_column": target_column,
            "reasoning_column": reasoning_column,
            "prompt_column": prompt_column,
            "train_allowed": train_allowed,
            "content_sha256": stable_hash(cleaned),
        },
        ground_truth=output,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--target-column", required=True)
    p.add_argument("--reasoning-column", default=None)
    p.add_argument("--prompt-column", default=None)
    p.add_argument("--instruction", default=None)
    p.add_argument("--train-allowed", default="review", choices=["true", "false", "review"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--manifest", default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    input_path = Path(args.input)
    output_path = Path(args.output)
    manifest_path = Path(args.manifest) if args.manifest else output_path.with_suffix(output_path.suffix + ".manifest.json")
    require_new_manifest(manifest_path)
    df = read_table(input_path)
    requested_columns = [args.target_column, args.reasoning_column, args.prompt_column]
    missing_columns = [name for name in requested_columns if name and name not in df.columns]
    if missing_columns:
        raise ValueError(f"columns not found: {missing_columns}; available={list(df.columns)}")
    count = 0
    with AtomicJsonlWriter(output_path) as writer:
        for idx, row in df.iterrows():
            if args.limit is not None and count >= args.limit:
                break
            rec = row_to_record(
                row.to_dict(),
                row_idx=idx,
                source=args.source,
                target_column=args.target_column,
                reasoning_column=args.reasoning_column,
                prompt_column=args.prompt_column,
                instruction=args.instruction,
                train_allowed=args.train_allowed,
            )
            writer.write(rec)
            count += 1

    if count == 0:
        output_path.unlink(missing_ok=True)
        raise ValueError("conversion produced zero SFT records")
    manifest = make_manifest(
        artifact_type="normalization",
        script="scripts/tabular_to_jsonl.py",
        source={"platform": "mixed", "id": args.source},
        inputs=[file_entry(input_path, "tabular_input")],
        outputs=[file_entry(output_path, "sft_jsonl")],
        metrics={
            "row_count": count,
            "input_rows": int(len(df)),
            "skipped_row_count": 0,
            "error_row_count": 0,
            "column_count": int(len(df.columns)),
            "columns": list(df.columns),
            "data_format_type": TEXT_DATA_FORMAT_TYPE,
            "limited": args.limit is not None and count < len(df),
        },
        policy={
            "train_allowed": args.train_allowed,
            "target_column": args.target_column,
            "reasoning_column": args.reasoning_column,
            "prompt_column": args.prompt_column,
            "direct_sft_materialization": True,
        },
    )
    write_manifest(manifest, manifest_path)
    print(json.dumps({"input": str(input_path), "output": str(output_path), "rows": count, "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

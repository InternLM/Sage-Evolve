#!/usr/bin/env python3
"""Convert a frozen SFT recipe (validated JSONL shards) into verl's parquet format.

verl's SFT dataset reads a parquet file and renders each row's messages through
the tokenizer's chat template. The pipeline's recipe is an ordered set of
immutable JSONL shards in the internal dialog format, so the conversion is a
separate, manifested artifact: inputs are enumerated explicitly in recipe order,
the output parquet is written once, and every scientific choice (reasoning
rendering, loss-mask policy, length bound) is recorded in the manifest.

The record-level contract shared by every OSS converter lives in
``recipe_common.py``, which must sit next to this script. What is verl-specific
and stays here: the parquet schema and ``--messages-key``, and the fact that
verl's stock multi-turn dataset supervises *every* assistant turn and nothing
else, so a per-turn loss mask it cannot honor blocks the conversion.

The converter blocks rather than approximates. A loss mask verl cannot
reproduce, a record whose content is not text, reasoning that already carries
think tags, or a row longer than the declared max length all stop the conversion
instead of silently changing the supervision contract.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from recipe_common import (
    INLINE_THINK_TEMPLATE,
    SUPERVISED_ROLE,
    ConversionError,
    accounting,
    add_common_arguments,
    convert_messages,
    count_tokens,
    iter_records,
    load_tokenizer,
    normalize_source,
    print_summary,
    reconcile,
    sha256_file,
    shard_report,
    stable_hash,
    validate_common_arguments,
    write_manifest,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - environment dependent
    raise SystemExit(
        "this converter writes verl's parquet input and needs pyarrow, which is "
        "not importable here. Install it for the interpreter that runs the "
        "conversion (pip install pyarrow), or run the conversion with the "
        "training image's python. Do not hand-write the parquet."
    ) from exc


BATCH_ROWS = 2000
OVERLONG_HINT = "data.truncation=error would abort training"


def check_loss_mask(messages: list[dict[str, Any]], policy: str, where: str) -> bool:
    """Return whether the record carries per-turn loss flags; block on mismatch.

    verl's stock multi-turn dataset supervises every assistant turn and nothing
    else. A recipe that disables loss on an assistant turn, or enables it on a
    non-assistant turn, cannot be trained faithfully without a custom dataset
    class, so the default policy refuses the conversion.
    """

    carries_flags = False
    conflicts: list[str] = []
    for index, message in enumerate(messages):
        if "loss" not in message:
            continue
        carries_flags = True
        flag = message["loss"]
        if not isinstance(flag, bool):
            conflicts.append(f"message[{index}].loss is not a boolean: {flag!r}")
            continue
        role = message.get("role")
        if role == SUPERVISED_ROLE and not flag:
            conflicts.append(f"message[{index}] is an unsupervised assistant turn")
        if role != SUPERVISED_ROLE and flag:
            conflicts.append(f"message[{index}] supervises a {role!r} turn")
    if conflicts and policy == "block":
        raise ConversionError(
            f"{where}: loss mask cannot be honored by verl's stock dataset "
            "(it supervises every assistant turn): "
            + "; ".join(conflicts)
            + ". Fix the data branch or register a reviewed custom dataset class "
            "via data.custom_cls; do not pass --loss-mask-policy ignore."
        )
    return carries_flags


def parquet_schema(reasoning_mode: str, messages_key: str) -> pa.Schema:
    message_fields = [
        pa.field("role", pa.string()),
        pa.field("content", pa.string()),
    ]
    if reasoning_mode == "field":
        message_fields.append(pa.field("reasoning_content", pa.string()))
    return pa.schema(
        [
            pa.field(messages_key, pa.list_(pa.struct(message_fields))),
            pa.field("source", pa.string()),
            pa.field("row_id", pa.string()),
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--messages-key",
        default="messages",
        help="Parquet column name; must match data.messages_key (default: messages)",
    )
    parser.add_argument(
        "--loss-mask-policy",
        default="block",
        choices=("block", "ignore"),
        help="Behavior when a record's per-turn loss mask is not reproducible",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs, output, manifest_path = validate_common_arguments(args)

    tokenizer = load_tokenizer(args.tokenizer, "verl") if args.tokenizer else None
    schema = parquet_schema(args.reasoning_mode, args.messages_key)
    output.parent.mkdir(parents=True, exist_ok=True)

    shard_reports: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    token_lengths: list[int] = []
    overlong: list[dict[str, Any]] = []
    loss_flag_rows = 0
    total_rows = 0

    handle, temp_name = tempfile.mkstemp(
        dir=str(output.parent), prefix=f".{output.name}.", suffix=".partial"
    )
    os.close(handle)
    temp_path = Path(temp_name)
    writer: pq.ParquetWriter | None = None
    try:
        writer = pq.ParquetWriter(temp_path, schema)
        batch: list[dict[str, Any]] = []

        def flush() -> None:
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()

        for shard_index, shard in enumerate(inputs):
            shard_rows = 0
            for line_number, record in iter_records(shard):
                where = f"{shard}:{line_number}"
                raw_messages = record.get(args.messages_key) or record.get("messages")
                messages = convert_messages(raw_messages, args.reasoning_mode, where)
                if check_loss_mask(
                    raw_messages if isinstance(raw_messages, list) else [],
                    args.loss_mask_policy,
                    where,
                ):
                    loss_flag_rows += 1
                source = normalize_source(record.get("source"))
                row_id = record.get("row_id") or stable_hash(
                    {"shard": shard_index, "messages": messages}
                )
                batch.append(
                    {
                        args.messages_key: messages,
                        "source": source,
                        "row_id": str(row_id),
                    }
                )
                source_counts[source] = source_counts.get(source, 0) + 1
                shard_rows += 1
                total_rows += 1

                if tokenizer is not None:
                    length = count_tokens(tokenizer, messages, where)
                    token_lengths.append(length)
                    if args.max_length is not None and length > args.max_length:
                        overlong.append(
                            {"location": where, "row_id": str(row_id), "tokens": length}
                        )

                if len(batch) >= BATCH_ROWS:
                    flush()

            shard_reports.append(shard_report(shard_index, shard, shard_rows))

        flush()
        writer.close()
        writer = None

        reconcile(args, total_rows, overlong, OVERLONG_HINT)
        os.replace(temp_path, output)
    finally:
        if writer is not None:
            writer.close()
        if temp_path.exists():
            temp_path.unlink()

    manifest = {
        "artifact_type": "verl_sft_parquet_manifest",
        "schema_version": "1.0",
        "framework": "verl",
        "output": {
            "path": str(output),
            "sha256": sha256_file(output),
            "bytes": output.stat().st_size,
            "rows": total_rows,
            "messages_key": args.messages_key,
            "columns": [field.name for field in schema],
        },
        "inputs": shard_reports,
        "source_manifest": args.source_manifest,
        "settings": {
            "reasoning_mode": args.reasoning_mode,
            "reasoning_render": (
                INLINE_THINK_TEMPLATE if args.reasoning_mode == "inline_think" else None
            ),
            "loss_mask_policy": args.loss_mask_policy,
            "tokenizer": args.tokenizer,
            "max_length": args.max_length,
            "on_overlong": args.on_overlong,
        },
        "accounting": accounting(
            args,
            total_rows,
            source_counts,
            token_lengths,
            overlong,
            {"rows_with_loss_flags": loss_flag_rows},
        ),
    }
    write_manifest(manifest_path, manifest)
    print_summary(
        output,
        manifest_path,
        total_rows,
        manifest["accounting"]["token_statistics"],
        overlong,
        args.max_length,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConversionError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

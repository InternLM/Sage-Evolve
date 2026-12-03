#!/usr/bin/env python3
"""Convert a frozen SFT recipe (validated JSONL shards) into slime's prompt-data JSONL.

slime trains SFT through its rollout path: ``Dataset`` reads one record per
line, takes ``--input-key`` as the prompt, and — because ``--apply-chat-template``
must stay off for SFT — hands the raw message list to
``slime.rollout.sft_rollout.generate_rollout``, which asks
``MultiTurnLossMaskGenerator`` to produce ``(token_ids, loss_mask)``. So the
conversion target is a JSONL file, not a tokenized dataset, and the thing that
has to survive it is the loss mask.

The record-level contract shared by every OSS converter lives in
``recipe_common.py``, which must sit next to this script. What is slime-specific
and stays here:

- **Loss masks are expressible, but only to disable.** All four mask families
  honor a per-message ``step_loss_mask`` of 0, so the recipe's ``loss: false``
  converts natively. Nothing can *enable* loss on a non-assistant turn, so
  ``loss: true`` on one blocks.
- **A fully masked record is a trap.** ``generate_rollout`` computes
  ``response_length`` as "from the first 1 to the end" — zero when no token is
  supervised — and then slices ``loss_mask[-0:]``, which in Python is the
  *whole* list rather than an empty one. Such a record would ship a
  full-length mask with a zero-length response, so it blocks.
- **``distill_qwen`` sees only two turns.** That generator builds the prompt
  from ``messages[:1]`` and the response from ``messages[-1]["content"]``;
  everything in between is silently discarded, as is any
  ``reasoning_content`` field.
- **``qwen3_5`` locates answers by searching rendered text.** A record whose
  content carries ``<|im_start|>``/``<|im_end|>`` moves the span boundary, so
  control markers block.
- **slime does not length-filter list prompts.** ``filter_long_prompt`` warns
  and returns the samples unchanged unless the prompt is a string, so the
  length bound is enforced here or nowhere.
- **slime's JSONL reader skips malformed lines silently** (it prints and
  continues), so the written file is re-read and its parsed row count asserted
  against what was written.
- **The tail of the dataset is dropped.** ``num_rollout_per_epoch`` is
  ``len(dataset) // rollout_batch_size``, floor division, so
  ``rows % rollout_batch_size`` rows never train. Pass
  ``--rollout-batch-size`` to make that a checked number instead of a surprise.
"""

from __future__ import annotations

import argparse
import json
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
    check_control_markers,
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

# One converter serves both slime and miles: miles forked slime and kept the JSONL
# prompt-data / step_loss_mask contract, but its mask_utils offers fewer families
# (no qwen3_5). --framework picks which set is legal; slime stays the default.
FRAMEWORK_LOSS_MASK_TYPES = {
    "slime": ("qwen", "qwen3", "qwen3_5", "distill_qwen"),
    "miles": ("qwen", "qwen3", "distill_qwen"),
}
LOSS_MASK_TYPES = FRAMEWORK_LOSS_MASK_TYPES["slime"]
STEP_LOSS_MASK_KEY = "step_loss_mask"
OVERLONG_HINT = (
    "slime does not length-filter list prompts, so the row reaches the trainer"
)


def apply_loss_mask(
    raw_messages: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    policy: str,
    where: str,
) -> bool:
    """Carry the recipe's per-turn loss flags into slime's ``step_loss_mask``.

    Returns whether the record carried any flag. ``messages`` is mutated in
    place and stays positionally aligned with ``raw_messages``.
    """

    carries_flags = False
    masked_assistants = 0
    assistant_turns = 0
    conflicts: list[str] = []

    for index, raw in enumerate(raw_messages):
        role = raw.get("role")
        if role == SUPERVISED_ROLE:
            assistant_turns += 1
        if "loss" not in raw:
            continue
        carries_flags = True
        flag = raw["loss"]
        if not isinstance(flag, bool):
            conflicts.append(f"message[{index}].loss is not a boolean: {flag!r}")
            continue
        if role != SUPERVISED_ROLE:
            if flag:
                # step_loss_mask can only subtract. There is no mask family in
                # which a non-assistant turn receives loss.
                conflicts.append(
                    f"message[{index}] asks to supervise a {role!r} turn, which no "
                    "slime loss-mask family can express"
                )
            continue
        if flag:
            continue
        masked_assistants += 1
        if policy == "step_mask":
            messages[index][STEP_LOSS_MASK_KEY] = 0

    if policy == "block" and masked_assistants:
        conflicts.append(
            f"{masked_assistants} assistant turn(s) are unsupervised and "
            "--loss-mask-policy block refuses to encode them"
        )
    if conflicts:
        raise ConversionError(f"{where}: " + "; ".join(conflicts))

    if assistant_turns and masked_assistants == assistant_turns:
        raise ConversionError(
            f"{where}: every assistant turn is unsupervised. slime computes "
            "response_length=0 for such a record and then slices loss_mask[-0:], "
            "which returns the whole mask instead of an empty one, so the sample "
            "would train with a length-inconsistent mask. Drop the row in the "
            "data branch."
        )
    return carries_flags


def check_mask_family(
    loss_mask_type: str,
    messages: list[dict[str, Any]],
    reasoning_mode: str,
    where: str,
) -> None:
    """Block records the selected loss-mask family cannot represent."""

    if loss_mask_type == "qwen3_5":
        check_control_markers(messages, where)
        return
    if loss_mask_type != "distill_qwen":
        return

    roles = [message.get("role") for message in messages]
    if len(messages) != 2 or roles[0] == "system" or roles[-1] != SUPERVISED_ROLE:
        raise ConversionError(
            f"{where}: --loss-mask-type distill_qwen builds the prompt from "
            f"messages[:1] and the response from messages[-1] only, so roles "
            f"{roles} would be silently truncated. Use a single user turn "
            "followed by a single assistant turn, or choose another mask family."
        )
    if reasoning_mode == "field":
        raise ConversionError(
            f"{where}: --reasoning-mode field is unobservable under "
            "distill_qwen, which tokenizes messages[-1]['content'] directly and "
            "never renders a reasoning_content field. Use inline_think or drop."
        )


def verify_written_rows(path: Path, expected_rows: int) -> int:
    """Re-read the output the way slime does and assert nothing was lost.

    slime's reader catches ``json.JSONDecodeError`` per line, prints, and
    continues, so a malformed row silently shrinks the dataset rather than
    failing the job. Counting what slime would actually parse turns that into a
    conversion-time error.
    """

    parsed = 0
    lines = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            lines += 1
            try:
                json.loads(line)
            except ValueError:
                continue
            parsed += 1
    if lines != expected_rows or parsed != expected_rows:
        raise ConversionError(
            f"written output does not read back as {expected_rows} rows "
            f"({lines} non-empty lines, {parsed} parseable). slime would train on "
            f"{parsed} rows without reporting an error."
        )
    return parsed


def epoch_accounting(rows: int, rollout_batch_size: int | None) -> dict[str, Any]:
    if rollout_batch_size is None:
        return {"rollout_batch_size": None}
    if rollout_batch_size <= 0:
        raise ConversionError("--rollout-batch-size must be positive")
    per_epoch = rows // rollout_batch_size
    return {
        "rollout_batch_size": rollout_batch_size,
        "num_rollout_per_epoch": per_epoch,
        "rows_trained_per_epoch": per_epoch * rollout_batch_size,
        "rows_dropped_per_epoch": rows - per_epoch * rollout_batch_size,
    }


def check_epoch_coverage(report: dict[str, Any], policy: str, rows: int) -> None:
    if report.get("rollout_batch_size") is None:
        return
    if report["num_rollout_per_epoch"] == 0:
        raise ConversionError(
            f"{rows} rows is fewer than --rollout-batch-size "
            f"{report['rollout_batch_size']}: slime computes num_rollout_per_epoch=0 "
            "and asserts num_rollout > 0 after the whole cluster is up. Lower the "
            "rollout batch size or grow the recipe."
        )
    dropped = report["rows_dropped_per_epoch"]
    if dropped and policy == "block":
        raise ConversionError(
            f"{dropped} of {rows} rows never train: num_rollout_per_epoch is "
            f"floor({rows} / {report['rollout_batch_size']}) = "
            f"{report['num_rollout_per_epoch']}, and slime drops the remainder of "
            "every epoch. Choose a --rollout-batch-size that divides the recipe, "
            "or pass --on-dropped-tail report to accept the loss explicitly."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--messages-key",
        default="messages",
        help="Record key holding the prompt; must match --input-key (default: messages)",
    )
    parser.add_argument(
        "--framework",
        default="slime",
        choices=tuple(FRAMEWORK_LOSS_MASK_TYPES),
        help="Target trainer (default: slime); decides the legal --loss-mask-type set",
    )
    parser.add_argument(
        "--loss-mask-type",
        required=True,
        choices=LOSS_MASK_TYPES,
        help="The --loss-mask-type the training job will use; decides what is representable",
    )
    parser.add_argument(
        "--loss-mask-policy",
        default="step_mask",
        choices=("step_mask", "block"),
        help=(
            "step_mask (default) encodes recipe loss:false as slime's "
            "step_loss_mask=0; block refuses any unsupervised assistant turn"
        ),
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        help="Planned --rollout-batch-size; enables the dropped-tail accounting",
    )
    parser.add_argument(
        "--on-dropped-tail",
        default="block",
        choices=("block", "report"),
        help="Behavior when rows %% rollout_batch_size != 0 (default: block)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    legal_types = FRAMEWORK_LOSS_MASK_TYPES[args.framework]
    if args.loss_mask_type not in legal_types:
        raise ConversionError(
            f"--loss-mask-type {args.loss_mask_type} is not offered by {args.framework} "
            f"(choices: {', '.join(legal_types)})"
        )
    inputs, output, manifest_path = validate_common_arguments(args)

    tokenizer = load_tokenizer(args.tokenizer, args.framework) if args.tokenizer else None
    output.parent.mkdir(parents=True, exist_ok=True)

    shard_reports: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    token_lengths: list[int] = []
    overlong: list[dict[str, Any]] = []
    loss_flag_rows = 0
    masked_turn_rows = 0
    total_rows = 0

    handle, temp_name = tempfile.mkstemp(
        dir=str(output.parent), prefix=f".{output.name}.", suffix=".partial"
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8") as sink:
            for shard_index, shard in enumerate(inputs):
                shard_rows = 0
                for line_number, record in iter_records(shard):
                    where = f"{shard}:{line_number}"
                    raw_messages = record.get(args.messages_key) or record.get("messages")
                    messages = convert_messages(raw_messages, args.reasoning_mode, where)
                    check_mask_family(
                        args.loss_mask_type, messages, args.reasoning_mode, where
                    )
                    if apply_loss_mask(
                        raw_messages, messages, args.loss_mask_policy, where
                    ):
                        loss_flag_rows += 1
                    if any(STEP_LOSS_MASK_KEY in message for message in messages):
                        masked_turn_rows += 1

                    source = normalize_source(record.get("source"))
                    row_id = str(
                        record.get("row_id")
                        or stable_hash({"shard": shard_index, "messages": messages})
                    )
                    payload = {
                        args.messages_key: messages,
                        "metadata": {"source_name": source, "row_id": row_id},
                    }
                    sink.write(
                        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    source_counts[source] = source_counts.get(source, 0) + 1
                    shard_rows += 1
                    total_rows += 1

                    if tokenizer is not None:
                        length = count_tokens(tokenizer, messages, where)
                        token_lengths.append(length)
                        if args.max_length is not None and length > args.max_length:
                            overlong.append(
                                {"location": where, "row_id": row_id, "tokens": length}
                            )

                shard_reports.append(shard_report(shard_index, shard, shard_rows))

        reconcile(args, total_rows, overlong, OVERLONG_HINT)
        epochs = epoch_accounting(total_rows, args.rollout_batch_size)
        check_epoch_coverage(epochs, args.on_dropped_tail, total_rows)
        verify_written_rows(temp_path, total_rows)
        os.replace(temp_path, output)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    manifest = {
        "artifact_type": f"{args.framework}_sft_jsonl_manifest",
        "schema_version": "1.0",
        "framework": args.framework,
        "output": {
            "path": str(output.resolve()),
            "sha256": sha256_file(output),
            "bytes": output.stat().st_size,
            "rows": total_rows,
            "messages_key": args.messages_key,
            "metadata_key": "metadata",
            "metadata_fields": ["source_name", "row_id"],
        },
        "inputs": shard_reports,
        "source_manifest": args.source_manifest,
        "settings": {
            "reasoning_mode": args.reasoning_mode,
            "reasoning_render": (
                INLINE_THINK_TEMPLATE if args.reasoning_mode == "inline_think" else None
            ),
            "loss_mask_type": args.loss_mask_type,
            "loss_mask_policy": args.loss_mask_policy,
            "tokenizer": args.tokenizer,
            "max_length": args.max_length,
            "on_overlong": args.on_overlong,
            "on_dropped_tail": args.on_dropped_tail,
            # The launch spec must not set --apply-chat-template: the SFT rollout
            # needs the raw message list to build a loss mask from.
            "apply_chat_template": False,
        },
        "accounting": accounting(
            args,
            total_rows,
            source_counts,
            token_lengths,
            overlong,
            {
                "rows_with_loss_flags": loss_flag_rows,
                "rows_with_step_loss_mask": masked_turn_rows,
                **epochs,
            },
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
    dropped = epochs.get("rows_dropped_per_epoch")
    if dropped:
        print(
            f"WARNING: {dropped} rows per epoch are dropped by "
            f"num_rollout_per_epoch = {total_rows} // {args.rollout_batch_size}"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConversionError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

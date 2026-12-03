#!/usr/bin/env python3
"""Convert a frozen SFT recipe (validated JSONL shards) into an AReaL HuggingFace Arrow dataset.

AReaL's generic SFT data path (``areal/dataset/__init__.py``) falls back to
``datasets.load_from_disk(path)`` for any path that does not match one of its
built-in benchmark names, and ``SFTTrainer`` / ``LMEngine._train_lm`` consumes
pre-tokenized rows carrying ``input_ids`` and an unshifted ``loss_mask``
(``LMEngine._train_lm`` applies ``torch.roll(..., shifts=-1)`` internally).

The record-level contract shared by every OSS converter lives in
``recipe_common.py``, which must sit next to this script. What is AReaL-specific
and stays here:

- **Pre-tokenization is mandatory.** ``--tokenizer`` is required because the
  output dataset stores ``input_ids`` and ``loss_mask`` directly rather than
  raw message lists.
- **Per-turn loss masks are honored natively.** Assistant turns with
  ``loss: false`` receive ``0`` in ``loss_mask`` under ``--loss-mask-policy
  mask`` (the default); enabling loss on a non-assistant turn blocks, and a
  record with zero supervised tokens blocks.
- **Exact turn-boundary alignment is verified.** Each supervised assistant turn
  is located by incremental ``apply_chat_template`` prefix matching (with
  ``return_assistant_tokens_mask=True`` as a verified fallback when the
  template supports it). If a chat template rewrites earlier turns
  non-monotonically so the span cannot be proven, conversion blocks rather than
  guessing token boundaries.
- **Built-in dataset path-routing collision check.** AReaL's
  ``_get_custom_dataset`` dispatches on substrings of ``train_dataset.path``
  (e.g. ``gsm8k``, ``swe``). The converter refuses output paths that would be
  hijacked by a built-in loader.
- **Dropped-tail accounting.** AReaL's ``create_dataloader`` sets
  ``drop_sampler_last=True`` and ``drop_last=True`` for training, so
  ``rows % batch_size`` rows are dropped each epoch and ``rows < batch_size``
  yields 0 training steps. Pass ``--batch-size`` to check this at conversion
  time.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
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
    iter_records,
    load_tokenizer,
    normalize_source,
    print_summary,
    reconcile,
    shard_report,
    stable_hash,
    summarize_tokens,
    validate_common_arguments,
    write_manifest,
)

try:
    from datasets import Dataset, load_from_disk
except ImportError as exc:  # pragma: no cover - environment dependent
    raise SystemExit(
        "this converter writes AReaL's HuggingFace Arrow dataset and needs the "
        "'datasets' package, which is not importable here. Install it for the "
        "interpreter that runs the conversion (pip install datasets), or run "
        "the conversion with the training image's python."
    ) from exc


# Substrings and regexes that trigger built-in loaders in areal/dataset/__init__.py
# instead of the generic datasets.load_from_disk() fallback.
BUILTIN_DATASET_SUBSTRINGS = (
    "gsm8k",
    "clevr_count_70k",
    "geometry3k",
    "virl39k",
    "hh-rlhf",
    "torl_data",
    "dapo-math-17k",
)
SWE_PATH_PATTERN = re.compile(r"(?:^|[/_\-.])swe(?:[/_\-.]|$)")

OVERLONG_HINT = (
    "rows exceeding train_dataset.max_length or actor.mb_spec.max_tokens_per_mb "
    "would be filtered out or fail microbatch packing in AReaL"
)


def check_output_path_routing(output: Path) -> None:
    """Block output paths that AReaL's _get_custom_dataset would misroute."""

    path_str = str(output)
    lower = path_str.lower()
    for token in BUILTIN_DATASET_SUBSTRINGS:
        if token in lower:
            raise ConversionError(
                f"output path {output} contains {token!r}, which triggers AReaL's "
                "built-in dataset loader instead of datasets.load_from_disk(). "
                "Choose a neutral directory name such as data/train_areal."
            )
    if SWE_PATH_PATTERN.search(lower):
        raise ConversionError(
            f"output path {output} matches AReaL's SWE dataset path pattern, "
            "which hijacks _get_custom_dataset() away from load_from_disk(). "
            "Choose a neutral directory name such as data/train_areal."
        )


def _extract_ids(rendered: Any) -> list[int]:
    if isinstance(rendered, list):
        return [int(x) for x in rendered]
    if hasattr(rendered, "get") and "input_ids" in rendered:
        return [int(x) for x in rendered["input_ids"]]
    if hasattr(rendered, "input_ids"):
        return [int(x) for x in rendered.input_ids]
    raise ConversionError(
        f"unexpected return type from apply_chat_template: {type(rendered).__name__}"
    )


def resolve_turn_supervision(
    raw_messages: list[dict[str, Any]],
    policy: str,
    where: str,
) -> tuple[list[bool], bool, int]:
    """Resolve per-turn supervision flags; return (supervise_turn, carries_flags, masked_assistants)."""

    supervise: list[bool] = []
    carries_flags = False
    masked_assistants = 0
    assistant_turns = 0
    conflicts: list[str] = []

    for index, raw in enumerate(raw_messages):
        role = raw.get("role")
        is_assistant = role == SUPERVISED_ROLE
        if is_assistant:
            assistant_turns += 1

        if "loss" not in raw:
            supervise.append(is_assistant)
            continue

        carries_flags = True
        flag = raw["loss"]
        if not isinstance(flag, bool):
            conflicts.append(f"message[{index}].loss is not a boolean: {flag!r}")
            supervise.append(False)
            continue

        if not is_assistant:
            if flag:
                conflicts.append(
                    f"message[{index}] asks to supervise a {role!r} turn, which "
                    "the chat-template SFT supervision contract does not allow"
                )
            supervise.append(False)
            continue

        if flag:
            supervise.append(True)
        else:
            masked_assistants += 1
            if policy == "block":
                conflicts.append(
                    f"message[{index}] is an unsupervised assistant turn and "
                    "--loss-mask-policy block refuses to mask it"
                )
            supervise.append(False)

    if conflicts:
        raise ConversionError(f"{where}: " + "; ".join(conflicts))
    if assistant_turns and masked_assistants == assistant_turns:
        raise ConversionError(
            f"{where}: every assistant turn is unsupervised; AReaL SFT requires "
            "at least one supervised token per sample. Drop the row in the data branch."
        )
    return supervise, carries_flags, masked_assistants


def tokenize_with_loss_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    supervise_turn: list[bool],
    where: str,
) -> tuple[list[int], list[int]]:
    """Render messages with the base chat template and produce aligned (input_ids, loss_mask)."""

    try:
        full_ids = _extract_ids(
            tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
        )
    except Exception as exc:  # noqa: BLE001
        raise ConversionError(
            f"{where}: the base model's chat template cannot render this record: {exc}"
        ) from exc

    if not full_ids:
        raise ConversionError(f"{where}: rendered input_ids is empty")

    loss_mask = [0] * len(full_ids)
    prefix_monotonic = True

    for index, should_supervise in enumerate(supervise_turn):
        if not should_supervise:
            continue
        try:
            prompt_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    messages[:index], tokenize=True, add_generation_prompt=True
                )
            )
            upto_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    messages[: index + 1], tokenize=True, add_generation_prompt=False
                )
            )
        except Exception:  # noqa: BLE001
            prefix_monotonic = False
            break

        if (
            len(prompt_ids) >= len(upto_ids)
            or len(upto_ids) > len(full_ids)
            or full_ids[: len(prompt_ids)] != prompt_ids
            or full_ids[: len(upto_ids)] != upto_ids
        ):
            prefix_monotonic = False
            break

        for pos in range(len(prompt_ids), len(upto_ids)):
            loss_mask[pos] = 1

    if not prefix_monotonic:
        # Fallback: only valid when every assistant turn is supervised and the
        # tokenizer's template natively emits assistant_masks.
        all_assistants_supervised = all(
            supervise_turn[i]
            for i, msg in enumerate(messages)
            if msg.get("role") == SUPERVISED_ROLE
        )
        if not all_assistants_supervised:
            raise ConversionError(
                f"{where}: chat template does not preserve token prefixes across "
                "turns, so per-turn loss masking cannot be verified"
            )
        try:
            tracked = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_assistant_tokens_mask=True,
                return_dict=True,
            )
            tracked_ids = _extract_ids(tracked["input_ids"])
            tracked_mask = [int(x) for x in tracked["assistant_masks"]]
        except Exception as exc:  # noqa: BLE001
            raise ConversionError(
                f"{where}: chat template is non-monotonic across turns and does "
                f"not support return_assistant_tokens_mask=True: {exc}"
            ) from exc
        if len(tracked_ids) != len(tracked_mask) or not any(tracked_mask):
            raise ConversionError(
                f"{where}: return_assistant_tokens_mask produced an empty or "
                "misaligned mask; cannot verify supervision boundaries"
            )
        full_ids = tracked_ids
        loss_mask = tracked_mask

    if len(full_ids) != len(loss_mask) or not any(loss_mask):
        raise ConversionError(
            f"{where}: tokenization produced zero supervised tokens"
        )
    return full_ids, loss_mask


def sha256_directory(directory: Path) -> str:
    """Compute a deterministic SHA-256 over all files inside a saved HF Dataset directory."""

    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    for path in files:
        rel = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(rel + b"\x00")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\x00")
    return digest.hexdigest()


def directory_bytes(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def epoch_accounting(rows: int, batch_size: int | None) -> dict[str, Any]:
    if batch_size is None:
        return {"batch_size": None}
    if batch_size <= 0:
        raise ConversionError("--batch-size must be positive")
    steps_per_epoch = rows // batch_size
    return {
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "rows_trained_per_epoch": steps_per_epoch * batch_size,
        "rows_dropped_per_epoch": rows - steps_per_epoch * batch_size,
    }


def check_epoch_coverage(report: dict[str, Any], policy: str, rows: int) -> None:
    if report.get("batch_size") is None:
        return
    if report["steps_per_epoch"] == 0:
        raise ConversionError(
            f"{rows} rows is fewer than --batch-size {report['batch_size']}: "
            "AReaL's training dataloader uses drop_last=True, which would yield "
            "0 steps per epoch and exit without training. Lower batch_size or "
            "grow the recipe."
        )
    dropped = report["rows_dropped_per_epoch"]
    if dropped and policy == "block":
        raise ConversionError(
            f"{dropped} of {rows} rows never train: steps_per_epoch is "
            f"floor({rows} / {report['batch_size']}) = {report['steps_per_epoch']}, "
            "and AReaL's training dataloader drops the remainder of every epoch. "
            "Choose a --batch-size that divides the recipe, or pass "
            "--on-dropped-tail report to accept the loss explicitly."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--messages-key",
        default="messages",
        help="Input JSONL key holding the conversation list (default: messages)",
    )
    parser.add_argument(
        "--loss-mask-policy",
        default="mask",
        choices=("mask", "block"),
        help=(
            "mask (default) zeroes loss_mask for recipe assistant turns with "
            "loss:false; block refuses any unsupervised assistant turn"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Planned train_dataset.batch_size; enables dropped-tail accounting",
    )
    parser.add_argument(
        "--on-dropped-tail",
        default="block",
        choices=("block", "report"),
        help="Behavior when rows %% batch_size != 0 (default: block)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.tokenizer:
        raise ConversionError(
            "--tokenizer is required for AReaL: the converted dataset stores "
            "pre-tokenized input_ids and loss_mask columns"
        )
    inputs, output, manifest_path = validate_common_arguments(args)
    check_output_path_routing(output)

    tokenizer = load_tokenizer(args.tokenizer, "areal")
    output.parent.mkdir(parents=True, exist_ok=True)

    shard_reports: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    token_lengths: list[int] = []
    supervised_lengths: list[int] = []
    overlong: list[dict[str, Any]] = []
    loss_flag_rows = 0
    masked_turn_rows = 0
    total_rows = 0

    all_input_ids: list[list[int]] = []
    all_loss_masks: list[list[int]] = []

    for shard_index, shard in enumerate(inputs):
        shard_rows = 0
        for line_number, record in iter_records(shard):
            where = f"{shard}:{line_number}"
            raw_messages = record.get(args.messages_key) or record.get("messages")
            messages = convert_messages(raw_messages, args.reasoning_mode, where)
            supervise_turn, carries_flags, masked_assistants = resolve_turn_supervision(
                raw_messages, args.loss_mask_policy, where
            )
            if carries_flags:
                loss_flag_rows += 1
            if masked_assistants:
                masked_turn_rows += 1

            input_ids, loss_mask = tokenize_with_loss_mask(
                tokenizer, messages, supervise_turn, where
            )
            all_input_ids.append(input_ids)
            all_loss_masks.append(loss_mask)

            source = normalize_source(record.get("source"))
            row_id = str(
                record.get("row_id")
                or stable_hash({"shard": shard_index, "messages": messages})
            )
            source_counts[source] = source_counts.get(source, 0) + 1
            shard_rows += 1
            total_rows += 1

            length = len(input_ids)
            token_lengths.append(length)
            supervised_lengths.append(sum(loss_mask))
            if args.max_length is not None and length > args.max_length:
                overlong.append(
                    {"location": where, "row_id": row_id, "tokens": length}
                )

        shard_reports.append(shard_report(shard_index, shard, shard_rows))

    reconcile(args, total_rows, overlong, OVERLONG_HINT)
    epochs = epoch_accounting(total_rows, args.batch_size)
    check_epoch_coverage(epochs, args.on_dropped_tail, total_rows)

    temp_dir = Path(
        tempfile.mkdtemp(dir=str(output.parent), prefix=f".{output.name}.", suffix=".partial")
    )
    try:
        dataset = Dataset.from_dict(
            {"input_ids": all_input_ids, "loss_mask": all_loss_masks}
        )
        dataset.save_to_disk(str(temp_dir))

        reloaded = load_from_disk(str(temp_dir))
        if len(reloaded) != total_rows or set(reloaded.column_names) != {
            "input_ids",
            "loss_mask",
        }:
            raise ConversionError(
                f"reloaded Arrow dataset mismatch: rows={len(reloaded)} "
                f"(expected {total_rows}), columns={reloaded.column_names}"
            )
        os.replace(temp_dir, output)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    manifest = {
        "artifact_type": "areal_sft_dataset_manifest",
        "schema_version": "1.0",
        "framework": "areal",
        "output": {
            "path": str(output),
            "format": "huggingface_arrow_disk",
            "sha256": sha256_directory(output),
            "bytes": directory_bytes(output),
            "rows": total_rows,
            "columns": ["input_ids", "loss_mask"],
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
            "on_dropped_tail": args.on_dropped_tail,
        },
        "accounting": accounting(
            args,
            total_rows,
            source_counts,
            token_lengths,
            overlong,
            {
                "supervised_token_statistics": summarize_tokens(supervised_lengths),
                "rows_with_loss_flags": loss_flag_rows,
                "rows_with_masked_turns": masked_turn_rows,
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
            f"steps_per_epoch = {total_rows} // {args.batch_size}"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConversionError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

#!/usr/bin/env python3
"""Finalize and validate XTuner HuggingFace ``hf-<step>`` checkpoints for the engine monitor.

XTuner's SFT trainer writes HuggingFace checkpoints directly as ``hf-<step>``
directories under ``work_dir`` (either at the root of ``work_dir`` or inside a
timestamped run subdirectory created by XTuner). Two gaps still occur in
practice and are closed here without duplicating multi-hundred-gigabyte weights:

1. **Metadata and index completeness.** Single-file saves omit
   ``model.safetensors.index.json``, and some runs omit one of the tokenizer
   files expected by ``LightweightTrainMonitor``. Missing metadata is
   back-filled from ``--base-model`` and missing indexes are synthesized from
   the safetensors headers.
2. **Explicit stop-token contract.** A Base checkpoint's ``config.json`` often
   declares only pretraining EOS while SFT supervises the chat turn terminator
   (for example ``<|im_end|>``). When ``--eos-token-id`` / ``--pad-token-id``
   are passed, ``generation_config.json`` is atomically written and read back
   for every selected ``hf-<step>`` directory.

This script is copied into ``iter_NNN/scripts/`` alongside ``hf_export_common.py``
and runs on ``NODE_RANK == 0`` immediately after XTuner finishes training.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from hf_export_common import (
    ExportError,
    add_common_arguments,
    copy_metadata,
    ensure_index,
    has_full_weights,
    select_steps,
    validate_export,
    write_generation_config,
    write_report,
)

HF_STEP_PATTERN = re.compile(r"hf-(\d+)$")


def step_number(path: Path) -> int:
    match = HF_STEP_PATTERN.fullmatch(path.name)
    if not match:
        raise ExportError(f"not an XTuner hf-<step> directory: {path}")
    return int(match.group(1))


def find_hf_checkpoints(work_dir: Path) -> list[Path]:
    """Discover all non-hidden ``hf-<step>`` directories under ``work_dir``."""

    found: list[Path] = []
    for candidate in work_dir.rglob("hf-*"):
        if not candidate.is_dir():
            continue
        if any(part.startswith(".") for part in candidate.relative_to(work_dir).parts):
            continue
        if HF_STEP_PATTERN.fullmatch(candidate.name):
            found.append(candidate)
    return sorted(found, key=lambda path: (step_number(path), path.stat().st_mtime, str(path)))


def finalize_checkpoint(args: argparse.Namespace, checkpoint: Path) -> dict[str, Any]:
    step = step_number(checkpoint)
    if not has_full_weights(checkpoint):
        raise ExportError(
            f"XTuner checkpoint carries no non-empty weight files: {checkpoint}. "
            "Check that HF export is enabled in XTUNER_CONFIG_FILE and training "
            "reached a save step."
        )

    metadata_sources: list[Path] = []
    if args.base_model:
        metadata_sources.append(Path(args.base_model).expanduser())
    provenance = copy_metadata(checkpoint, metadata_sources)
    index_report = ensure_index(checkpoint)
    stop_report = write_generation_config(
        checkpoint, args.eos_token_id, args.pad_token_id
    )
    validation = validate_export(checkpoint)
    print(f"validated {checkpoint}", flush=True)
    return {
        "step": step,
        "checkpoint": str(checkpoint.resolve()),
        "action": "validated",
        "metadata_provenance": provenance,
        **index_report,
        **stop_report,
        **validation,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.set_defaults(steps="all")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work_dir = Path(args.work_dir).expanduser()
    if not work_dir.is_dir():
        raise ExportError(f"work dir does not exist: {work_dir}")

    discovered = find_hf_checkpoints(work_dir)
    if not discovered:
        raise ExportError(
            f"no hf-<step> directory found under {work_dir}. Ensure XTuner's "
            "config writes HuggingFace checkpoints into work_dir (or enable "
            "HF export on save/end of training)."
        )

    selected = select_steps(args.steps, discovered, step_number)
    exports = [finalize_checkpoint(args, checkpoint) for checkpoint in selected]
    write_report(
        args.report,
        work_dir,
        {
            "artifact_type": "xtuner_hf_export_report",
            "schema_version": "1.0",
            "framework": "xtuner",
            "work_dir": str(work_dir),
            "steps_available": [step_number(path) for path in discovered],
            "exports": exports,
        },
        exports[-1]["step"],
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExportError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

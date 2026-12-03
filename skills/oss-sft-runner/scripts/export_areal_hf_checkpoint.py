#!/usr/bin/env python3
"""Publish AReaL's native Saver HF output as the ``hf-<step>`` export the engine monitor validates.

AReaL's ``Saver`` (``areal/utils/saver.py``) writes HuggingFace checkpoints at::

    <fileroot>/checkpoints/<user>/<experiment_name>/<trial_name>/default/
        epoch<E>epochstep<S>globalstep<G>/

via ``engine.save(SaveLoadMeta(weight_format="hf", with_optim=False, ...))``.
There are three gaps between that output and the engine monitor's contract:

1. **Path and naming.** The monitor globs ``<work_dir>/hf-*`` and parses the
   step number from ``hf-<step>``. AReaL nests saves under ``fileroot`` with
   ``epoch<E>epochstep<S>globalstep<G>`` names.
2. **Index file for single-shard models.** ``save_pretrained`` writes a single
   ``model.safetensors`` without ``model.safetensors.index.json`` when weights
   fit in one shard; the monitor requires the index file.
3. **Stop contract and metadata.** Base checkpoints often carry a pretraining
   ``eos_token_id`` in ``config.json`` rather than the chat turn terminator
   supervised during SFT, so ``generation_config.json`` must be written from
   the explicitly supplied ``--eos-token-id`` values.

Publishing moves the directory with ``os.replace`` (or copies under
``--keep-source``) into a dot-prefixed staging directory ``.hf-<step>.partial``,
back-fills missing metadata, synthesizes ``model.safetensors.index.json`` when
absent, writes ``generation_config.json``, validates against the monitor's
exact acceptance rule, and renames into ``<work_dir>/hf-<step>``.

Step numbering: ``hf-<N>`` where ``N = globalstep + 1`` (completed training
steps, because AReaL's ``global_step`` loop is 0-indexed). The native epoch,
epoch-step, and 0-indexed globalstep are recorded in the export report.
"""

from __future__ import annotations

import argparse
import getpass
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from hf_export_common import (
    ExportError,
    add_common_arguments,
    copy_metadata,
    ensure_index,
    finalize_export,
    has_full_weights,
    reuse_existing_export,
    select_steps,
    staging_path,
    target_path,
    validate_export,
    write_generation_config,
    write_report,
)

DEFAULT_FILEROOT_NAME = ".areal-fileroot"
SAVE_DIR_PATTERN = re.compile(r"epoch(\d+)epochstep(\d+)globalstep(\d+)$")


def parse_save_dir(path: Path) -> tuple[int, int, int]:
    match = SAVE_DIR_PATTERN.fullmatch(path.name)
    if not match:
        raise ExportError(
            f"not an AReaL Saver directory: {path} "
            "(expected epoch<E>epochstep<S>globalstep<G>)"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def completed_steps(path: Path) -> int:
    _, _, global_step = parse_save_dir(path)
    return global_step + 1


def resolve_save_root(args: argparse.Namespace, work_dir: Path) -> Path:
    if args.save_root:
        return Path(args.save_root).expanduser()

    fileroot = (
        Path(args.fileroot).expanduser()
        if args.fileroot
        else work_dir / DEFAULT_FILEROOT_NAME
    )
    if args.experiment_name and args.trial_name:
        user = args.user or getpass.getuser()
        candidate = (
            fileroot
            / "checkpoints"
            / user
            / args.experiment_name
            / args.trial_name
            / args.model_name
        )
        if candidate.is_dir():
            return candidate

    checkpoints_root = fileroot / "checkpoints"
    if checkpoints_root.is_dir():
        matches = sorted(
            path
            for path in checkpoints_root.glob(f"*/*/*/{args.model_name}")
            if path.is_dir()
        )
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ExportError(
                f"multiple AReaL save roots under {checkpoints_root}: "
                f"{[str(m) for m in matches]}. Pass --save-root or "
                "--experiment-name/--trial-name."
            )

    raise ExportError(
        f"no AReaL Saver checkpoint directory found under {fileroot}. "
        "Check that saver.fileroot matches cluster.fileroot and that "
        "saver.freq_epochs / saver.freq_steps triggered at least one save."
    )


def find_saved_exports(save_root: Path) -> list[Path]:
    if not save_root.is_dir():
        return []
    return sorted(
        (
            path
            for path in save_root.iterdir()
            if path.is_dir() and SAVE_DIR_PATTERN.fullmatch(path.name)
        ),
        key=completed_steps,
    )


def claim_staging(source: Path, staging: Path) -> str:
    if source.is_dir() and staging.exists():
        shutil.rmtree(staging)
    if source.is_dir():
        staging.parent.mkdir(parents=True, exist_ok=True)
        source.replace(staging)
        return "moved"
    if staging.is_dir():
        print(f"resuming from existing staging directory: {staging}", flush=True)
        return "resumed"
    raise ExportError(
        f"neither AReaL's save output {source} nor staging directory {staging} exists"
    )


def copy_staging(source: Path, staging: Path) -> str:
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(source, staging)
    return "copied"


def export_checkpoint(
    args: argparse.Namespace, source: Path, work_dir: Path
) -> dict[str, Any]:
    epoch, epoch_step, global_step = parse_save_dir(source)
    step = global_step + 1
    target = target_path(work_dir, step)
    staging = staging_path(work_dir, step)

    reused = reuse_existing_export(target, step, args.force)
    if reused is not None:
        return {
            **reused,
            "areal_epoch": epoch,
            "areal_epoch_step": epoch_step,
            "areal_global_step": global_step,
        }

    action = (
        copy_staging(source, staging)
        if args.keep_source
        else claim_staging(source, staging)
    )

    if not has_full_weights(staging):
        raise ExportError(
            f"AReaL Saver output carries no non-empty weight files: {staging}. "
            "The save was interrupted or wrote a LoRA/empty directory; do not "
            "publish it as a full HF checkpoint."
        )

    metadata_sources: list[Path] = []
    if args.base_model:
        metadata_sources.append(Path(args.base_model).expanduser())
    provenance = copy_metadata(staging, metadata_sources)
    index_report = ensure_index(staging)
    stop_report = write_generation_config(
        staging, args.eos_token_id, args.pad_token_id
    )
    report = validate_export(staging)

    finalize_export(staging, target)
    return {
        "step": step,
        "checkpoint": str(target),
        "action": "exported",
        "staging_action": action,
        "areal_epoch": epoch,
        "areal_epoch_step": epoch_step,
        "areal_global_step": global_step,
        "areal_save_dir": str(source),
        "metadata_provenance": provenance,
        **index_report,
        **stop_report,
        **report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--save-root",
        help=(
            "Explicit directory holding AReaL's epoch*epochstep*globalstep* "
            "directories (overrides --fileroot/--experiment-name/--trial-name)"
        ),
    )
    parser.add_argument(
        "--fileroot",
        help=(
            "AReaL cluster.fileroot / saver.fileroot directory "
            f"(default: <work-dir>/{DEFAULT_FILEROOT_NAME})"
        ),
    )
    parser.add_argument("--experiment-name", help="AReaL experiment_name")
    parser.add_argument("--trial-name", help="AReaL trial_name")
    parser.add_argument(
        "--user", help="Username segment under checkpoints/<user>/ (default: current user)"
    )
    parser.add_argument(
        "--model-name",
        default="default",
        help="Model subdirectory under trial_name/ (default: default)",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help=(
            "Copy instead of moving AReaL's save output. Doubles disk footprint; "
            "use only when fileroot is on a different filesystem than work_dir."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work_dir = Path(args.work_dir).expanduser()
    if not work_dir.is_dir():
        raise ExportError(f"work dir does not exist: {work_dir}")

    save_root = resolve_save_root(args, work_dir)
    if save_root.name.startswith("hf-"):
        raise ExportError(
            f"--save-root must not match the monitor's hf-* glob: {save_root}"
        )

    saved = find_saved_exports(save_root)
    if not saved:
        published = sorted(path.name for path in work_dir.glob("hf-*") if path.is_dir())
        raise ExportError(
            f"no epoch*epochstep*globalstep* save under {save_root}; AReaL wrote "
            "no HuggingFace checkpoint. Check saver.freq_epochs / saver.freq_steps "
            f"and whether total_train_steps ended on a save point. Already published: {published}"
        )

    selected = select_steps(args.steps, saved, completed_steps)
    exports = [export_checkpoint(args, source, work_dir) for source in selected]
    remaining = [
        str(path) for path in find_saved_exports(save_root) if path not in selected
    ]
    write_report(
        args.report,
        work_dir,
        {
            "artifact_type": "areal_hf_export_report",
            "schema_version": "1.0",
            "framework": "areal",
            "work_dir": str(work_dir),
            "save_root": str(save_root),
            "step_numbering": "hf-<completed steps> == areal globalstep + 1",
            "global_steps_available": [parse_save_dir(path)[2] for path in saved],
            "steps_available": [completed_steps(path) for path in saved],
            "unexported_saves": remaining,
            "exports": exports,
        },
        exports[-1]["step"],
    )
    if remaining:
        print(
            f"WARNING: {len(remaining)} saved checkpoint(s) were not exported and "
            "still occupy the save root: " + ", ".join(remaining),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExportError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

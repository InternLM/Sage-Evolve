#!/usr/bin/env python3
"""Export a verl FSDP SFT checkpoint into the HuggingFace layout the engine monitor validates.

verl writes per-rank sharded state (``global_step_<n>/[actor/]model_world_size_*.pt``)
plus a ``huggingface/`` directory that only carries full weights when
``hf_model`` is in ``checkpoint.save_contents``. The engine-owned train monitor
(``src/monitoring/train_monitor.py``) instead requires, under the submission's
``work_dir``, a ``hf-<step>`` directory holding ``config.json``,
``tokenizer_config.json``, ``tokenizer.json`` and a ``model.safetensors.index.json``
whose every shard exists and is non-empty.

This script bridges the two, inside the training job, on rank 0:

1. locate the requested ``global_step_*`` checkpoint(s) and their shard directory;
2. reuse an already-complete ``huggingface/`` export, or merge the shards with
   verl's own merger;
3. fill the metadata files from the step export and then the base model;
4. synthesize ``model.safetensors.index.json`` when the merge produced
   unsharded weights;
5. optionally write the explicit stop contract into ``generation_config.json``;
6. validate, then rename the staging directory into ``hf-<step>``.

Steps 3-6 are the framework-agnostic half and live in ``hf_export_common.py``,
which must be copied into the iteration next to this script. Staging uses a
dot-prefixed name so the monitor never observes a half-written ``hf-*``. The
script is idempotent: an already-valid export is left alone.
"""

from __future__ import annotations

import argparse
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
    run_command,
    select_steps,
    staging_path,
    target_path,
    validate_export,
    write_generation_config,
    write_report,
)

SHARD_PATTERN = "model_world_size_*.pt"


def step_number(path: Path) -> int:
    match = re.fullmatch(r"global_step_(\d+)", path.name)
    if not match:
        raise ExportError(f"not a verl step directory: {path}")
    return int(match.group(1))


def find_step_dirs(work_dir: Path) -> list[Path]:
    candidates = {
        path for path in work_dir.rglob("global_step_*") if path.is_dir()
    }
    return sorted(candidates, key=step_number)


def find_shard_dir(step_dir: Path) -> Path:
    """Return the directory holding the per-rank shards (flat SFT or ``actor/``)."""

    for candidate in (step_dir, step_dir / "actor"):
        if candidate.is_dir() and any(candidate.glob(SHARD_PATTERN)):
            return candidate
    nested = sorted(
        {path.parent for path in step_dir.rglob(SHARD_PATTERN)}
    )
    if len(nested) == 1:
        return nested[0]
    if not nested:
        raise ExportError(
            f"no {SHARD_PATTERN} shards under {step_dir}; the checkpoint is "
            "incomplete or was saved without 'model' in checkpoint.save_contents"
        )
    raise ExportError(
        f"multiple shard directories under {step_dir}: "
        + ", ".join(str(item) for item in nested)
        + "; pass --shard-dir to choose one"
    )


def merger_commands(
    args: argparse.Namespace, shard_dir: Path, target: Path
) -> list[list[str]]:
    """Candidate merge invocations, most current surface first.

    verl moved the merger from ``scripts/model_merger.py`` to the
    ``verl.model_merger`` module and renamed its output flag along the way, so
    the surface is probed rather than assumed. ``--merger-command`` pins it.
    """

    python = args.python or sys.executable
    if args.merger_command:
        template = args.merger_command
        rendered = template.format(local_dir=str(shard_dir), target_dir=str(target))
        return [rendered.split()]

    commands: list[list[str]] = [
        [python, "-m", "verl.model_merger", "merge",
         "--backend", "fsdp", "--local_dir", str(shard_dir),
         "--target_dir", str(target)],
    ]
    if args.verl_root:
        legacy = Path(args.verl_root) / "scripts" / "model_merger.py"
        if legacy.is_file():
            commands.append(
                [python, str(legacy), "merge", "--backend", "fsdp",
                 "--local_dir", str(shard_dir), "--target_dir", str(target)]
            )
            commands.append(
                [python, str(legacy), "--backend", "fsdp",
                 "--local_dir", str(shard_dir), "--hf_model_path", str(target)]
            )
    return commands


def merge_shards(args: argparse.Namespace, shard_dir: Path, staging: Path) -> list[str]:
    attempts: list[str] = []
    for command in merger_commands(args, shard_dir, staging):
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        completed = run_command(command)
        tail = "\n".join(completed.stdout.splitlines()[-20:])
        if completed.returncode == 0 and has_full_weights(staging):
            attempts.append(f"ok: {' '.join(command)}")
            return attempts
        attempts.append(
            f"failed (exit {completed.returncode}): {' '.join(command)}\n{tail}"
        )
    raise ExportError(
        "every merger invocation failed; pass --merger-command for this checkout:\n"
        + "\n".join(attempts)
    )


def export_step(args: argparse.Namespace, step_dir: Path, work_dir: Path) -> dict[str, Any]:
    step = step_number(step_dir)
    target = target_path(work_dir, step)
    staging = staging_path(work_dir, step)

    reused = reuse_existing_export(target, step, args.force)
    if reused is not None:
        return reused

    shard_dir = Path(args.shard_dir).expanduser() if args.shard_dir else find_shard_dir(step_dir)
    hf_source = shard_dir / "huggingface"

    if staging.exists():
        shutil.rmtree(staging)

    if has_full_weights(hf_source):
        print(f"reusing hf_model export at {hf_source}", flush=True)
        shutil.copytree(hf_source, staging)
        merge_log = [f"copied: {hf_source}"]
    else:
        merge_log = merge_shards(args, shard_dir, staging)

    metadata_sources = [hf_source]
    if args.base_model:
        metadata_sources.append(Path(args.base_model).expanduser())
    provenance = copy_metadata(staging, metadata_sources)
    index_report = ensure_index(staging)
    stop_report = write_generation_config(staging, args.eos_token_id, args.pad_token_id)
    report = validate_export(staging)

    finalize_export(staging, target)
    return {
        "step": step,
        "checkpoint": str(target),
        "action": "exported",
        "shard_dir": str(shard_dir),
        "metadata_provenance": provenance,
        "merge_log": merge_log,
        **index_report,
        **stop_report,
        **report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--verl-root", help="Framework checkout, for the legacy merger script")
    parser.add_argument("--shard-dir", help="Override shard-directory discovery for one step")
    parser.add_argument("--python", help="Python executable used for the merger")
    parser.add_argument(
        "--merger-command",
        help="Explicit merge command template using {local_dir} and {target_dir}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work_dir = Path(args.work_dir).expanduser()
    if not work_dir.is_dir():
        raise ExportError(f"work dir does not exist: {work_dir}")

    step_dirs = find_step_dirs(work_dir)
    if not step_dirs:
        raise ExportError(
            f"no global_step_* checkpoint under {work_dir}; training saved nothing "
            "(check trainer.save_freq and trainer.default_local_dir)"
        )

    exports = [
        export_step(args, step_dir, work_dir)
        for step_dir in select_steps(args.steps, step_dirs, step_number)
    ]
    write_report(
        args.report,
        work_dir,
        {
            "artifact_type": "verl_hf_export_report",
            "schema_version": "1.0",
            "work_dir": str(work_dir),
            "steps_available": [step_number(path) for path in step_dirs],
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

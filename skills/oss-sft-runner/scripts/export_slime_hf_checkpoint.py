#!/usr/bin/env python3
"""Publish slime's native ``--save-hf`` output as the ``hf-<step>`` export the engine monitor validates.

slime's Megatron backend already writes a complete HuggingFace checkpoint when
``--save-hf`` is set: ``slime/backends/megatron_utils/hf_checkpoint_saver.py``
copies every non-weight asset from ``--hf-checkpoint``, writes shards as
``model-0000N-of-0000M.safetensors``, and writes a ``model.safetensors.index.json``
carrying ``metadata.total_size`` plus a complete ``weight_map``. So unlike verl
there is nothing to merge — but there are still two gaps between that output and
the monitor's contract, and both matter:

1. **Naming.** slime writes to ``save_hf.format(rollout_id=...)``, not to
   ``hf-<step>``. The launch spec deliberately points ``--save-hf`` at a staging
   root whose name does not match the monitor's ``hf-*`` glob, so the monitor
   cannot observe a checkpoint while the trainer is still writing shards into
   it. Publishing it under the monitored name is this script's job.
2. **Completeness.** The copied assets are whatever the base checkpoint happened
   to ship, and the stop contract supervised during SFT is frequently not the
   one in the base ``config.json``. The export back-fills missing metadata and
   writes ``generation_config.json`` from the explicitly supplied stop tokens.

Publishing moves the directory with ``os.replace`` instead of copying it: the
staging root lives under the same ``work_dir``, so a multi-hundred-gigabyte
checkpoint is published by two renames and never duplicated on disk. The
intermediate name is dot-prefixed, so a crash between the renames leaves
something the monitor ignores rather than a half-valid checkpoint, and a re-run
resumes from it.

Step numbering: ``hf-<N>`` where ``N`` is the number of **completed rollouts**
(``rollout_id + 1``), so a finished single-rollout run exports ``hf-1`` rather
than ``hf-0``, and the number increases with training progress the way the
monitor's ``checkpoint_step`` is read downstream. The slime-native
``rollout_id`` and its Megatron ``iter_*`` directory are recorded in the report
so the two numbering schemes can be reconciled.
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
    select_steps,
    staging_path,
    target_path,
    validate_export,
    write_generation_config,
    write_report,
)

DEFAULT_STAGING_ROOT = ".slime-hf-export"
MILES_COMPLETE_MARKER = ".complete"
FRAMEWORK_STAGING_ROOTS = {"slime": ".slime-hf-export", "miles": ".miles-hf-export"}
ROLLOUT_PATTERN = re.compile(r"rollout_(\d+)$")


def rollout_id(path: Path) -> int:
    match = ROLLOUT_PATTERN.fullmatch(path.name)
    if not match:
        raise ExportError(
            f"not a slime --save-hf output directory: {path} "
            "(expected the launch spec's rollout_{rollout_id} naming)"
        )
    return int(match.group(1))


def completed_rollouts(path: Path) -> int:
    return rollout_id(path) + 1


def find_saved_exports(staging_root: Path) -> list[Path]:
    if not staging_root.is_dir():
        return []
    return sorted(
        (
            path
            for path in staging_root.iterdir()
            if path.is_dir() and ROLLOUT_PATTERN.fullmatch(path.name)
        ),
        key=rollout_id,
    )


def find_megatron_iteration(work_dir: Path, rollout: int) -> str | None:
    """Locate the Megatron save that accompanies this HF save, for provenance.

    slime writes ``<--save>/iter_<rollout_id:07d>``. It is not required for the
    export to succeed; it is recorded so an auditor can tie ``hf-<N>`` back to
    the trainer's own checkpoint without re-deriving the off-by-one.
    """

    name = f"iter_{rollout:07d}"
    for candidate in work_dir.rglob(name):
        if candidate.is_dir():
            return str(candidate)
    return None


def claim_staging(source: Path, staging: Path) -> str:
    """Move slime's output into the export staging directory.

    A previous attempt may have already claimed it; in that case the source is
    gone and the staging directory is the authority. Re-running the export must
    then continue from staging rather than fail on a missing source.
    """

    if source.is_dir() and staging.exists():
        # Both exist: the earlier attempt failed before publishing and slime
        # wrote the save again. The fresh trainer output wins.
        shutil.rmtree(staging)
    if source.is_dir():
        staging.parent.mkdir(parents=True, exist_ok=True)
        source.replace(staging)
        return "moved"
    if staging.is_dir():
        print(f"resuming from existing staging directory: {staging}", flush=True)
        return "resumed"
    raise ExportError(
        f"neither slime's save output {source} nor the staging directory "
        f"{staging} exists; nothing to export"
    )


def copy_staging(source: Path, staging: Path) -> str:
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(source, staging)
    return "copied"


def export_rollout(
    args: argparse.Namespace, source: Path, work_dir: Path
) -> dict[str, Any]:
    rollout = rollout_id(source)
    step = completed_rollouts(source)
    target = target_path(work_dir, step)
    staging = staging_path(work_dir, step)

    reused = reuse_existing_export(target, step, args.force)
    if reused is not None:
        return {**reused, "slime_rollout_id": rollout}

    # miles' write_checkpoint_dir() writes the final rollout_<id> directory IN PLACE
    # (it rmtree's and recreates it, no temp-then-rename) and drops the
    # ``.complete`` marker only after every rank finished. A directory without the
    # marker is a save in progress or one that failed, and ``save_hf_model`` only
    # logs export errors, so the marker is the only completeness signal.
    if args.framework == "miles" and source.is_dir() and not (source / MILES_COMPLETE_MARKER).is_file():
        raise ExportError(
            f"miles --save-hf output {source} has no {MILES_COMPLETE_MARKER} marker: "
            "the save was interrupted or failed (miles logs HF export errors instead "
            "of raising); do not publish it as a checkpoint."
        )

    action = copy_staging(source, staging) if args.keep_source else claim_staging(source, staging)

    if not has_full_weights(staging):
        raise ExportError(
            f"the {args.framework} --save-hf output carries no non-empty weight files: {staging}. "
            "The save was interrupted, or --save-hf pointed somewhere the trainer "
            "never wrote; do not publish it as a checkpoint."
        )

    metadata_sources: list[Path] = []
    if args.base_model:
        metadata_sources.append(Path(args.base_model).expanduser())
    provenance = copy_metadata(staging, metadata_sources)
    # slime writes the index itself; this only covers a checkout or quantization
    # path that produced a single unsharded model.safetensors.
    index_report = ensure_index(staging)
    stop_report = write_generation_config(staging, args.eos_token_id, args.pad_token_id)
    report = validate_export(staging)

    finalize_export(staging, target)
    return {
        "step": step,
        "checkpoint": str(target),
        "action": "exported",
        "staging_action": action,
        "slime_rollout_id": rollout,
        "slime_save_hf_dir": str(source),
        "megatron_checkpoint": find_megatron_iteration(work_dir, rollout),
        "metadata_provenance": provenance,
        **index_report,
        **stop_report,
        **report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--framework",
        default="slime",
        choices=tuple(FRAMEWORK_STAGING_ROOTS),
        help=(
            "Trainer that wrote the --save-hf output (default: slime). miles saves "
            "are only accepted once their .complete marker exists."
        ),
    )
    parser.add_argument(
        "--staging-root",
        help=(
            "Directory the launch spec's --save-hf template writes into "
            f"(default: <work-dir>/{DEFAULT_STAGING_ROOT}). Its name must not "
            "match the monitor's hf-* glob."
        ),
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help=(
            "Copy instead of moving slime's save output. Doubles the disk "
            "footprint of every exported checkpoint; use only when the staging "
            "root is on a different filesystem than the work dir."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work_dir = Path(args.work_dir).expanduser()
    if not work_dir.is_dir():
        raise ExportError(f"work dir does not exist: {work_dir}")

    staging_root = (
        Path(args.staging_root).expanduser()
        if args.staging_root
        else work_dir / FRAMEWORK_STAGING_ROOTS[args.framework]
    )
    if staging_root.name.startswith("hf-"):
        raise ExportError(
            f"--staging-root must not match the monitor's hf-* glob: {staging_root}. "
            "The monitor would accept a checkpoint the trainer is still writing."
        )

    saved = find_saved_exports(staging_root)
    if not saved:
        published = sorted(path.name for path in work_dir.glob("hf-*") if path.is_dir())
        raise ExportError(
            f"no rollout_* save under {staging_root}; {args.framework} wrote no HuggingFace "
            "checkpoint. Check that --save-hf is set with a {rollout_id} "
            f"placeholder, that --save and --save-interval are set ({args.framework} never "
            "saves when --save-interval is unset, not even on the final rollout), "
            f"and that training reached a save point. Already published: {published}"
        )

    selected = select_steps(args.steps, saved, completed_rollouts)
    exports = [export_rollout(args, source, work_dir) for source in selected]
    remaining = [
        str(path) for path in find_saved_exports(staging_root) if path not in selected
    ]
    write_report(
        args.report,
        work_dir,
        {
            "artifact_type": f"{args.framework}_hf_export_report",
            "schema_version": "1.0",
            "framework": args.framework,
            "work_dir": str(work_dir),
            "staging_root": str(staging_root),
            "step_numbering": "hf-<completed rollouts> == slime rollout_id + 1",
            "rollouts_available": [rollout_id(path) for path in saved],
            "steps_available": [completed_rollouts(path) for path in saved],
            "unexported_saves": remaining,
            "exports": exports,
        },
        exports[-1]["step"],
    )
    if remaining:
        print(
            f"WARNING: {len(remaining)} saved checkpoint(s) were not exported and "
            "still occupy the staging root: " + ", ".join(remaining),
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ExportError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

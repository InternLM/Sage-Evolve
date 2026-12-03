#!/usr/bin/env python3
"""Shared pieces of the in-job HuggingFace export adapters.

Every OSS training framework writes its own checkpoint layout, but the engine
owns exactly one acceptance rule (``src/monitoring/train_monitor.py``): under the
submission's ``work_dir`` there must be a ``hf-<step>`` directory holding
``config.json``, ``tokenizer_config.json``, ``tokenizer.json`` and a
``model.safetensors.index.json`` whose every shard exists and is non-empty, with
no ``.tmp`` / ``.partial`` / ``.incomplete`` residue inside.

That rule is the only thing the per-framework exporters have in common, so it
lives here once: metadata back-fill, index synthesis, the explicit stop
contract, validation, and the stage-then-rename publish step. A framework
exporter supplies only what is framework-specific — how to find a saved step and
how to get full weights into the staging directory.

This module is copied into ``iter_NNN/scripts/`` alongside the exporter that
imports it, and is therefore part of the frozen, hashed launch surface. It must
stay dependency-free (standard library only): it runs inside the training image
with whatever interpreter launched the job.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

# Metadata the monitor requires, plus the optional files worth carrying over.
REQUIRED_METADATA = ("config.json", "tokenizer_config.json", "tokenizer.json")
OPTIONAL_METADATA = (
    "generation_config.json",
    "special_tokens_map.json",
    "chat_template.json",
    "chat_template.jinja",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin")
PARTIAL_SUFFIXES = (".tmp", ".partial", ".incomplete")
INDEX_NAME = "model.safetensors.index.json"
# safetensors dtype -> bytes per element, for synthesizing an index total_size.
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

T = TypeVar("T")


class ExportError(RuntimeError):
    """The checkpoint could not be exported into a monitorable HuggingFace layout."""


def staging_path(work_dir: Path, step: int) -> Path:
    """Return the staging directory for ``step``.

    The dot prefix is load-bearing: the monitor globs ``hf-*``, so a staging
    name that matched it would let the monitor observe a half-written export and
    fail the iteration on a checkpoint that was still being assembled.
    """

    return work_dir / f".hf-{step}.partial"


def target_path(work_dir: Path, step: int) -> Path:
    return work_dir / f"hf-{step}"


def has_full_weights(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        path.suffix in WEIGHT_SUFFIXES and path.stat().st_size > 0
        for path in directory.iterdir()
        if path.is_file()
    )


def run_command(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    print("+ " + " ".join(command), flush=True)
    return subprocess.run(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def copy_metadata(staging: Path, sources: Iterable[Path]) -> dict[str, str]:
    """Back-fill required and optional metadata, recording where each came from."""

    provenance: dict[str, str] = {}
    source_dirs = [path for path in sources if path.is_dir()]
    for name in (*REQUIRED_METADATA, *OPTIONAL_METADATA):
        destination = staging / name
        if destination.exists():
            provenance.setdefault(name, "export")
            continue
        for source_dir in source_dirs:
            candidate = source_dir / name
            if candidate.is_file():
                shutil.copy2(candidate, destination)
                provenance[name] = str(source_dir)
                break
    return provenance


def read_safetensors_tensors(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ExportError(f"not a safetensors file: {path}")
        (length,) = struct.unpack("<Q", raw_length)
        header = json.loads(handle.read(length).decode("utf-8"))
    return {key: value for key, value in header.items() if key != "__metadata__"}


def tensor_bytes(entry: dict[str, Any]) -> int:
    dtype = str(entry.get("dtype", ""))
    size = DTYPE_BYTES.get(dtype)
    if size is None:
        offsets = entry.get("data_offsets") or [0, 0]
        return int(offsets[1]) - int(offsets[0])
    count = 1
    for dimension in entry.get("shape", []):
        count *= int(dimension)
    return count * size


def ensure_index(staging: Path) -> dict[str, Any]:
    """Guarantee ``model.safetensors.index.json``; synthesize it when absent.

    A save that fits the model in one file writes ``model.safetensors`` with no
    index, which the monitor rejects. The index is reconstructed from the
    safetensors headers rather than by re-reading tensors, so this stays cheap
    for a multi-hundred-gigabyte checkpoint.
    """

    index_path = staging / INDEX_NAME
    if index_path.is_file():
        return {"index": "export"}

    shards = sorted(
        path for path in staging.iterdir()
        if path.is_file() and path.suffix == ".safetensors"
    )
    if not shards:
        raise ExportError(
            f"no .safetensors weights in {staging}; the save produced "
            f"{sorted(path.name for path in staging.iterdir())}"
        )

    weight_map: dict[str, str] = {}
    total_size = 0
    for shard in shards:
        for name, entry in read_safetensors_tensors(shard).items():
            if name in weight_map:
                raise ExportError(
                    f"tensor {name} appears in both {weight_map[name]} and {shard.name}"
                )
            weight_map[name] = shard.name
            total_size += tensor_bytes(entry)
    if not weight_map:
        raise ExportError(f"safetensors headers in {staging} declare no tensors")

    index_path.write_text(
        json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"index": "synthesized", "tensors": len(weight_map), "shards": len(shards)}


def write_generation_config(
    staging: Path, eos_token_ids: list[int], pad_token_id: int | None
) -> dict[str, Any]:
    """Write the explicit stop contract into the exported checkpoint.

    A Base ``config.json`` often declares only the pretraining EOS while SFT
    supervises the chat turn terminator. Without this, inference does not stop
    and every downstream eval degrades silently instead of failing.
    """

    if not eos_token_ids and pad_token_id is None:
        return {"generation_config": "untouched"}

    path = staging / "generation_config.json"
    payload: dict[str, Any] = {}
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ExportError(f"existing generation_config.json is not an object: {path}")
    if eos_token_ids:
        payload["eos_token_id"] = (
            eos_token_ids[0] if len(eos_token_ids) == 1 else eos_token_ids
        )
    if pad_token_id is not None:
        payload["pad_token_id"] = pad_token_id

    temporary = path.with_suffix(".json.writing")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    read_back = json.loads(path.read_text(encoding="utf-8"))
    if read_back.get("eos_token_id") != payload.get("eos_token_id"):
        raise ExportError(f"generation_config.json read-back mismatch: {path}")
    return {"generation_config": "written", "eos_token_id": payload.get("eos_token_id")}


def validate_export(directory: Path) -> dict[str, Any]:
    """Apply the engine monitor's acceptance rule to ``directory``.

    Deliberately a copy of the monitor's logic rather than an import: the
    exporter runs inside the training image, where the orchestration package is
    not installed. The two must agree, so the monitor's rule is restated in the
    reference files and asserted by the skill's regression checks.
    """

    missing_metadata = [
        name for name in REQUIRED_METADATA if not (directory / name).is_file()
    ]
    index_path = directory / INDEX_NAME
    if not index_path.is_file():
        raise ExportError(f"export is missing {INDEX_NAME}: {directory}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ExportError(f"export has an invalid weight_map: {index_path}")
    shards = sorted(set(weight_map.values()))
    missing_shards = [
        name for name in shards
        if not (directory / name).is_file() or (directory / name).stat().st_size == 0
    ]
    partials = [
        path.name for path in directory.iterdir()
        if path.name.endswith(PARTIAL_SUFFIXES)
    ]
    if missing_metadata or missing_shards or partials:
        raise ExportError(
            "export validation failed: "
            f"missing_metadata={missing_metadata}, "
            f"missing_or_empty_shards={missing_shards}, partials={partials} "
            f"({directory})"
        )
    return {
        "tensor_count": len(weight_map),
        "shard_count": len(shards),
        "required_metadata_present": [*REQUIRED_METADATA, INDEX_NAME],
    }


def finalize_export(staging: Path, target: Path) -> None:
    """Publish a validated staging directory under its monitored name."""

    os.replace(staging, target)
    print(f"exported {target}", flush=True)


def reuse_existing_export(target: Path, step: int, force: bool) -> dict[str, Any] | None:
    """Return a 'reused' report when a valid export is already published.

    Re-running the export after a resumed or re-queued job must not duplicate
    work, and must not quietly leave a stale directory in place either: without
    ``--force`` an existing export is revalidated, and an invalid one raises.
    """

    if not target.is_dir():
        return None
    if force:
        print(f"--force: removing existing export {target}", flush=True)
        shutil.rmtree(target)
        return None
    report = validate_export(target)
    print(f"export already present and valid: {target}", flush=True)
    return {"step": step, "checkpoint": str(target), "action": "reused", **report}


def select_steps(
    selector: str, items: Sequence[T], step_of: Callable[[T], int]
) -> list[T]:
    """Resolve ``latest`` / ``all`` / ``N,M`` against discovered saves."""

    selector = selector.strip()
    if selector == "latest":
        return list(items[-1:])
    if selector == "all":
        return list(items)
    wanted = {int(item) for item in selector.split(",") if item.strip()}
    if not wanted:
        raise ExportError("--steps is empty; use 'latest', 'all', or a step list")
    selected = [item for item in items if step_of(item) in wanted]
    missing = wanted - {step_of(item) for item in selected}
    if missing:
        raise ExportError(f"requested steps not found under the work dir: {sorted(missing)}")
    return selected


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the arguments every framework exporter accepts identically."""

    parser.add_argument(
        "--work-dir",
        required=True,
        help="Submission work_dir: where the framework saved, and where hf-<step> is written",
    )
    parser.add_argument(
        "--steps",
        default="latest",
        help="'latest' (default), 'all', or a comma-separated list of step numbers",
    )
    parser.add_argument("--base-model", help="Base checkpoint, for missing metadata files")
    parser.add_argument(
        "--eos-token-id",
        action="append",
        type=int,
        default=[],
        help="Stop token id for the exported generation_config.json (repeatable)",
    )
    parser.add_argument("--pad-token-id", type=int, help="Pad token id for generation_config.json")
    parser.add_argument(
        "--force", action="store_true", help="Re-export even if hf-<step> already exists"
    )
    parser.add_argument("--report", help="Optional path for the export report JSON")
    return parser


def write_report(
    report_argument: str | None,
    work_dir: Path,
    payload: dict[str, Any],
    last_step: int,
) -> Path:
    report_path = (
        Path(report_argument).expanduser()
        if report_argument
        else work_dir / f"hf_export_{last_step}.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"report: {report_path}")
    return report_path

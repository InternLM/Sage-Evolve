#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from manifest_utils import make_manifest, write_manifest


DEFAULT_PROTECTED_SPLITS = ["test", "validation", "dev"]


def parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean value, got {value!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, help="Benchmark, capability, domain, language, or failure slice.")
    p.add_argument(
        "--target-type",
        choices=["benchmark", "capability", "failure_slice", "domain", "language", "mixed"],
        default="mixed",
    )
    p.add_argument(
        "--benchmark-train",
        choices=["allow", "review", "block"],
        default="review",
        help="Policy for official benchmark train splits.",
    )
    p.add_argument("--protected-splits", nargs="+", default=DEFAULT_PROTECTED_SPLITS)
    p.add_argument("--license-allowlist", nargs="*", default=[])
    p.add_argument("--max-download-bytes", type=int, default=None)
    p.add_argument("--allow-gated", type=parse_bool, default=False)
    p.add_argument("--allow-private", type=parse_bool, default=False)
    p.add_argument("--notes", nargs="*", default=[])
    p.add_argument("--output", required=True, help="Path to target_spec.json")
    p.add_argument("--manifest", default=None, help="Defaults to <output>.manifest.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    target_spec = {
        "target": args.target,
        "target_type": args.target_type,
        "training_policy": {
            "benchmark_train": args.benchmark_train,
            "protected_splits": args.protected_splits,
            "license_allowlist": args.license_allowlist,
            "max_download_bytes": args.max_download_bytes,
            "allow_gated": args.allow_gated,
            "allow_private": args.allow_private,
        },
        "required_artifacts": {
            "query_plan": "query_plan.json",
            "candidates": "candidates.json",
            "ranked_candidates": "ranked_candidates.json",
            "preview": "preview.jsonl",
            "download_manifest": "download_manifest.json",
            "sft_candidate": "dataset.v001.sft.jsonl",
            "sft_manifest": "dataset.v001.sft.jsonl.manifest.json",
            "sft_validation": "validation/run_001",
            "quality_report": "quality_report.md",
        },
        "notes": args.notes,
    }
    output.write_text(json.dumps(target_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = Path(args.manifest) if args.manifest else output.with_suffix(output.suffix + ".manifest.json")
    manifest = make_manifest(
        artifact_type="profile",
        script="scripts/target_spec.py",
        source={"platform": "local", "id": args.target},
        inputs=[],
        outputs=[{"path": output.as_posix(), "role": "target_spec"}],
        metrics={"protected_split_count": len(args.protected_splits)},
        policy=target_spec["training_policy"],
        notes=args.notes,
    )
    write_manifest(manifest, manifest_path)
    print(json.dumps({"output": str(output), "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

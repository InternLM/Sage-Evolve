#!/usr/bin/env python3
"""Download Hugging Face dataset files with a reproducible manifest.

Example:
  python hf_download_dataset.py \
    --repo-id openai/gsm8k \
    --patterns 'main/train-00000-of-00001.parquet' \
    --local-dir downloads/openai__gsm8k
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from manifest_utils import make_manifest, write_manifest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if rel_parts and rel_parts[0] == ".cache":
            continue
        files.append(path)
    return sorted(files)


def make_repo_dir_name(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="Dataset repo id, e.g. openai/gsm8k")
    parser.add_argument("--revision", default="main", help="Branch, tag, or commit hash")
    parser.add_argument("--local-dir", default=None, help="Destination directory")
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=None,
        help="Allow patterns passed to snapshot_download, e.g. 'main/*.parquet' README.md",
    )
    parser.add_argument("--token", default=None, help="HF token. Defaults to HF_TOKEN env if set.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--etag-timeout", type=float, default=30)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--no-symlinks",
        action="store_true",
        help="Deprecated upstream option compatibility: kept for CLI clarity; local_dir_use_symlinks is ignored by recent huggingface_hub.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    token = args.token or os.environ.get("HF_TOKEN")
    local_dir = Path(args.local_dir or f"downloads/{make_repo_dir_name(args.repo_id)}")
    local_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    info = api.dataset_info(
        repo_id=args.repo_id,
        revision=args.revision,
        token=token,
    )
    resolved_revision = getattr(info, "sha", None) or args.revision

    snapshot_path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(local_dir),
        allow_patterns=args.patterns,
        token=token,
        max_workers=args.max_workers,
        etag_timeout=args.etag_timeout,
        force_download=args.force_download,
        local_files_only=args.local_files_only,
    )

    files: list[dict[str, Any]] = []
    for path in iter_files(local_dir):
        if path.name == "download_manifest.json":
            continue
        rel = path.relative_to(local_dir).as_posix()
        files.append(
            {
                "path": rel,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    legacy_details = {
        "repo_id": args.repo_id,
        "repo_type": "dataset",
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "patterns": args.patterns,
        "local_dir": str(local_dir.resolve()),
        "snapshot_path": str(Path(snapshot_path).resolve()),
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
        "files": files,
    }
    manifest = make_manifest(
        artifact_type="download",
        script="scripts/hf_download_dataset.py",
        source={
            "platform": "huggingface",
            "id": args.repo_id,
            "url": f"https://huggingface.co/datasets/{args.repo_id}",
            "revision": resolved_revision,
        },
        inputs=[],
        outputs=[{**f, "role": "downloaded_file"} for f in files],
        metrics={
            "file_count": len(files),
            "total_size_bytes": sum(f.get("size_bytes", 0) for f in files),
        },
        policy={"patterns": args.patterns},
        details=legacy_details,
    )
    manifest_path = local_dir / "download_manifest.json"
    write_manifest(manifest, manifest_path)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise

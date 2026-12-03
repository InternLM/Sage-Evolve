#!/usr/bin/env python3
"""Download the official DiscoX data and prepare oss-eval-runner JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


DATASET_URL = (
    "https://huggingface.co/datasets/ByteDance-Seed/DiscoX/"
    "resolve/f6d3d51d0c37ed9052ff65e78bf6cd55b815c2aa/discox.json"
)
# SHA-256 for the pinned upstream revision above.
EXPECTED_SHA256 = "ed6c553b35149e7dcd8bed800bc0c87d99758fe8d1aef43c5af0fe90924bc643"
DEFAULT_DATA_ROOT = "./dataset"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{destination.name}.", dir=destination.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    temporary.write(block)
            temporary.flush()
            os.fsync(temporary.fileno())
            if temporary_path.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)


def prepare(raw_path: Path, output_path: Path) -> int:
    value = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not value:
        raise ValueError("official DiscoX file must be a non-empty JSON array")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"item {index} is not an object")
        prompt = item.get("prompt")
        reference = item.get("reference_list")
        item_id = item.get("prompt_id") or item.get("__internal_uuid__")
        if not all(isinstance(field, str) and field.strip() for field in (prompt, reference, item_id)):
            raise ValueError(f"item {index} lacks prompt, reference_list, or identifier")
        if item_id in seen:
            raise ValueError(f"duplicate DiscoX identifier: {item_id}")
        seen.add(item_id)
        prepared = dict(item)
        # oss-eval-runner requires a canonical `id`; retain the upstream
        # identifiers in the row as well for traceability and metadata.
        prepared["id"] = item_id
        rows.append(prepared)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary_path, output_path)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT),
        help="root directory for downloaded datasets",
    )
    parser.add_argument("--url", default=DATASET_URL)
    args = parser.parse_args()
    dataset_root = Path(args.data_root).expanduser().resolve() / "DiscoX"
    raw_path = dataset_root / "raw" / "discox.json"
    prepared_path = dataset_root / "prepared" / "discox.jsonl"
    download(args.url, raw_path)
    raw_sha256 = sha256(raw_path)
    if args.url == DATASET_URL and raw_sha256 != EXPECTED_SHA256:
        raise RuntimeError(
            f"checksum mismatch for pinned DiscoX data: expected {EXPECTED_SHA256}, "
            f"got {raw_sha256}"
        )
    count = prepare(raw_path, prepared_path)
    checksum_path = dataset_root / "checksums.sha256"
    checksum_path.write_text(f"{raw_sha256}  {raw_path.name}\n", encoding="utf-8")
    readme_path = dataset_root / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            "# DiscoX\n\n"
            f"Source: {args.url}\n"
            "License: CC-BY-4.0 (verify the upstream license before redistribution).\n"
            f"Prepared rows: {count}\n",
            encoding="utf-8",
        )
    print(json.dumps({"dataset": "DiscoX", "rows": count, "raw": str(raw_path), "prepared": str(prepared_path), "sha256": raw_sha256}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

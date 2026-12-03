#!/usr/bin/env python3
"""Prepare the LongGenBench (Wu et al., ICLR 2025) input snapshot.

LongGenBench = "Threading the Needle": a *long-generation* long-context
instruction-following benchmark. Each item gives a short instruction that asks
the model to generate a very long, block-structured document (e.g. a full year
of 365 daily diary entries) in which certain "check" events must appear at the
correct positions. Scoring later verifies, per check, whether the referenced
block actually contains the event (LLM yes/no judge) plus a rule-based
Completion Rate over how many required blocks were produced at all.

Two length tiers are combined into ONE dataset of 800 rows:
  * 16K tier  <- Dataset_short.json (400 rows, 52 or 100 blocks each)
  * 32K tier  <- Dataset_long.json  (400 rows, 300/361/365 blocks each)
"16K"/"32K" denote the expected *output* scale, not the input length (input
prompts average ~300-420 words).

Each prepared JSONL row carries:
  id        : "<tier>-<type>-<index>"  (globally unique)
  messages  : [{"role":"user","content":<official prompt verbatim>}]
              (official inference scripts send NO system message)
  reference : "" (LongGenBench has no gold reference text; scoring is
              check-based, so this is intentionally empty)
  metadata  : tier ("16K"/"32K"), type, number (expected block count),
              prefix, and the three check dicts (checks_once/range/periodic)
              -- everything scripts/longgenbench_eval.py needs, so scoring
              reads only this snapshot and never touches upstream again.

Source: https://github.com/mozhu621/LongGenBench (paper arXiv:2409.02076),
data files under Dataset/. Data is obtained by `git clone` through the lab
proxy (per-file raw.githubusercontent.com / the GitHub API are rate limited
on the shared proxy IP; clone is not), then every consumed file is
checksum-verified against the pinned SHA-256 below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_URL = "https://github.com/mozhu621/LongGenBench.git"
LICENSE = "MIT"

# SHA-256 of every upstream data file this script consumes.
# Pinned 2026-09-23 from github.com/mozhu621/LongGenBench main.
DATA_SHA256 = {
    "Dataset/Dataset_short.json": "3cf98c4badc330a93d1010f57f6658b09f2ebc2e6428a3df083b652d902d96e8",
    "Dataset/Dataset_long.json": "f61048da5ecfb1b717584af8b2dc5999198459e9b95aceedde2dcc6f5cdd35e7",
}
# (tier label, upstream file) — order fixes the row order in the output.
TIER_FILES = [
    ("16K", "Dataset/Dataset_short.json"),
    ("32K", "Dataset/Dataset_long.json"),
]
EXPECTED_ROWS_PER_TIER = 400

DEFAULT_OUT_DIR = Path(
    "./datasets/LongGenBench/prepared"
)

# Fields required on every upstream item (fail loudly if the schema drifts).
REQUIRED_ITEM_KEYS = (
    "prompt", "checks_once", "checks_range", "checks_periodic",
    "type", "prefix", "number",
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def clone_repo(dest: Path) -> None:
    """Clone the upstream repo (shallow; we verify exact data files by SHA-256)."""
    subprocess.run(
        ["git", "clone", "--quiet", "--depth", "1", REPO_URL, str(dest)],
        check=True,
    )


def read_verified(checkout: Path, rel: str, expected_sha: str) -> bytes:
    path = checkout / rel
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if digest != expected_sha:
        raise ValueError(
            f"{rel}: SHA-256 mismatch: expected {expected_sha}, got {digest}"
        )
    return data


def build_rows(items_by_tier: dict[str, list[dict]]) -> list[dict]:
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for tier, _file in TIER_FILES:
        items = items_by_tier[tier]
        # per-(tier,type) running index so ids are stable & human-readable
        type_counter: dict[str, int] = {}
        for item in items:
            missing = [k for k in REQUIRED_ITEM_KEYS if k not in item]
            if missing:
                raise ValueError(f"{tier} item missing keys {missing}: {item!r:.120}")
            itype = item["type"]
            idx = type_counter.get(itype, 0)
            type_counter[itype] = idx + 1
            # id: tier + type slug + index, e.g. "16K-Week-0001"
            slug = str(itype).replace(" ", "_")
            item_id = f"{tier}-{slug}-{idx:04d}"
            if item_id in seen_ids:
                raise ValueError(f"duplicate id generated: {item_id}")
            seen_ids.add(item_id)
            rows.append({
                "id": item_id,
                "messages": [
                    # official inference scripts send NO system message
                    {"role": "user", "content": item["prompt"]},
                ],
                "reference": "",
                "metadata": {
                    "tier": tier,
                    "type": itype,
                    "number": int(item["number"]),
                    "prefix": item["prefix"],
                    "checks_once": item["checks_once"],
                    "checks_range": item["checks_range"],
                    "checks_periodic": item["checks_periodic"],
                },
            })
    return rows


def write_jsonl(rows: list[dict], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_manifest(rows: list[dict], out_path: Path, manifest_path: Path) -> None:
    from collections import Counter
    tier_counts = Counter(r["metadata"]["tier"] for r in rows)
    type_counts = Counter(
        f'{r["metadata"]["tier"]}/{r["metadata"]["type"]}' for r in rows
    )
    check_totals = {
        "once": sum(len(r["metadata"]["checks_once"]) for r in rows),
        "range": sum(len(r["metadata"]["checks_range"]) for r in rows),
        "periodic": sum(len(r["metadata"]["checks_periodic"]) for r in rows),
    }
    manifest = {
        "dataset_id": "LongGenBench",
        "source_repo": REPO_URL,
        "license": LICENSE,
        "data_sha256": DATA_SHA256,
        "row_count": len(rows),
        "rows_by_tier": dict(tier_counts),
        "rows_by_tier_type": dict(type_counts),
        "check_totals": check_totals,
        "prepared_file": out_path.name,
        "prepared_file_sha256": sha256_bytes(out_path.read_bytes()),
        "notes": (
            "16K/32K are output-scale tiers, not input lengths. One row per "
            "official item; metadata carries the three check dicts + expected "
            "block count. reference is intentionally empty (check-based scoring)."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help=f"output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--checkout", type=Path, default=None,
        help="use an existing local checkout instead of cloning (offline/testing)",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_path = out_dir / "longgenbench.jsonl"
    manifest_path = out_dir / "longgenbench.manifest.json"

    # refuse to overwrite (prepared snapshots are immutable)
    for p in (out_path, manifest_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite existing {p}")

    out_dir.mkdir(parents=True, exist_ok=True)

    def load_from(checkout: Path) -> dict[str, list[dict]]:
        by_tier: dict[str, list[dict]] = {}
        for tier, rel in TIER_FILES:
            raw = read_verified(checkout, rel, DATA_SHA256[rel])
            items = json.loads(raw.decode("utf-8"))
            if len(items) != EXPECTED_ROWS_PER_TIER:
                raise ValueError(
                    f"{rel}: expected {EXPECTED_ROWS_PER_TIER} items, got {len(items)}"
                )
            by_tier[tier] = items
        return by_tier

    if args.checkout is not None:
        items_by_tier = load_from(args.checkout)
    else:
        with tempfile.TemporaryDirectory(prefix="lgb_clone_") as tmp:
            checkout = Path(tmp) / "repo"
            clone_repo(checkout)
            items_by_tier = load_from(checkout)

    rows = build_rows(items_by_tier)
    if len(rows) != EXPECTED_ROWS_PER_TIER * len(TIER_FILES):
        raise ValueError(f"expected 800 rows, built {len(rows)}")

    write_jsonl(rows, out_path)
    write_manifest(rows, out_path, manifest_path)

    print(f"wrote {len(rows)} rows -> {out_path}")
    print(f"wrote manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

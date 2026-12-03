#!/usr/bin/env python3
"""Prepare the LIFBench input snapshot (offline-ready, checksum-verified).

LIFBench (ACL 2025, arXiv:2411.07037) ships 11 per-task prompt files as JSON
*lists* under ``data/prompts/`` in the official repo
``SheldonWu0327/LIFBench-2024`` (MIT), pinned to commit
``adb554da3019f14ab0014f81b72f219260c0b42d``. This script clones the repo through
the lab proxy, SHA-256 verifies every consumed file, and flattens the 11 files
into a single prepared JSONL (2802 rows). Each row preserves the verbatim
``prompt``/``label``/``param`` plus ``length``/``ins_id``/``param_id`` so the
dedicated rule-based scorer ``scripts/lifbench_eval.py`` needs only this snapshot
(scoring is 100%% deterministic — NO LLM judge). ``metadata.max_generate_tokens``
carries the official per-task decode budget from ``evaluation/Inference.py``.

Downloading happens ONLY here (prepare stage, proxy allowed). The eval-run stage
reads this snapshot from disk and never touches the network for data.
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


REPO_URL = "https://github.com/SheldonWu0327/LIFBench-2024.git"
PINNED_COMMIT = "adb554da3019f14ab0014f81b72f219260c0b42d"
LICENSE = "MIT"

# The 11 task prompt files, in a stable order. SHA-256 of each file's content at
# PINNED_COMMIT (git cat-file -p HEAD:<path> | sha256sum).
TASK_FILES: dict[str, str] = {
    "list-single_query_id": "e30f5bb94c829aa7a4f724010d6178f23fce3c1e0da630a0afd69fa5b706add8",
    "list-multi_query_id": "b660d3ec7ca55d8e5cb31f37d4b93664d9be1cf6f06838d77d3dceb01beb6f9f",
    "list-offset_query_id": "480162bc927c4ba58f02353f5b372f0652cbc160ea6dfd3a0a3afff4a6a241d0",
    "list-offset_query_element": "6a218014fd03c5e2b47f04ec27929763453357295611a9c2fa32bb3fead115f5",
    "list-blur_offset_query_id": "6831104f7ed75df5f2c4c02364ae8748de4e96c057dbb0d2b827d60b614de67a",
    "list-blur_offset_query_element": "15daea700701c682a57ad943731a65c206550187a8afc92e718b0456592ed85b",
    "multidoc-batch_label": "ea4325a56f79a2ca9961ccd5314ffa33ee9391d765e4c7d1067641b1e90a5fd8",
    "multidoc-find_dup_text": "59f3859a468feedb3883e42287e3ff64cf863ab4f30b811b544a78cf1f09ed6f",
    "onedoc-qa": "addb12c511e0c17ad23224c390d3e11934405ea64c746bac62df7a309a2d9bf1",
    "onedoc-repeat": "c24162cd79cbc7fa188f140ea8ea0936bd52cf7c50a28f12cd35a86b0141b912",
    "onedoc-extract": "2e7e95dd037202ef6ede096e973a77d0898fa6ee545a11c65a442870938cf8b8",
}

# Official scoring source vendored (verbatim, SHA-locked) into the prepared
# snapshot so the eval-run stage can score fully offline. lifbench_eval.py
# re-verifies these SHAs before importing them. EvaluateFunc.py holds the 8
# rubric functions; ARS_Scores.py holds the per-task rubric weights. Evaluator.py
# aggregation (pandas/xlsx) is reimplemented in the scorer, not vendored.
SCORING_VENDOR_FILES: dict[str, str] = {
    "EvaluateFunc.py": "3a940b12273b482c0c597e423994a2b7a2b2e2cf5cf2abe5a6b9508d432f84a0",
    "ARS_Scores.py": "9dbb70164c00ba27df2f0fdc45c70bfcea7a1af1fd642cc9efd9f8044b07382e",
}
SCORING_VENDOR_DIRNAME = "lifbench_scoring_vendor"

MAX_GENERATE_TOKENS_DEFAULT = 512  # Inference.py MAX_GENERATE_TOKENS


def official_max_generate_tokens(task: str) -> int:
    """Verbatim port of Inference.py get_answers max_generate_tokens branch."""
    if task.startswith("list-") and "multi_query_id" not in task:
        return 100
    if "find_dup_text" in task or "batch_label" in task:
        return 4096
    return MAX_GENERATE_TOKENS_DEFAULT


DEFAULT_OUT_DIR = Path("./datasets/LIFBench/prepared")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def clone_pinned(dest: Path) -> None:
    """Clone the upstream repo and pin to PINNED_COMMIT."""
    subprocess.run(
        ["git", "clone", "--quiet", REPO_URL, str(dest)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--quiet", PINNED_COMMIT],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != PINNED_COMMIT:
        raise ValueError(f"checked-out commit {head} != pinned {PINNED_COMMIT}")


def read_verified_blob(checkout: Path, rel: str, expected_sha: str) -> bytes:
    """Return the pinned-commit blob bytes for ``rel`` after SHA verification."""
    blob = subprocess.run(
        ["git", "-C", str(checkout), "cat-file", "-p", f"HEAD:{rel}"],
        check=True, capture_output=True,
    ).stdout
    digest = sha256_bytes(blob)
    if digest != expected_sha:
        raise ValueError(f"{rel}: SHA-256 mismatch: expected {expected_sha}, got {digest}")
    return blob


def read_verified_task(checkout: Path, task: str, expected_sha: str) -> list[dict[str, Any]]:
    """Read data/prompts/<task>.json, verify SHA, return the parsed list.

    The working-tree checkout can occasionally be empty on this filesystem, so we
    read the blob content via ``git cat-file`` (authoritative) and verify against
    the pinned per-file SHA.
    """
    rel = f"data/prompts/{task}.json"
    blob = read_verified_blob(checkout, rel, expected_sha)
    data = json.loads(blob)
    if not isinstance(data, list):
        raise ValueError(f"{rel}: expected a JSON list, got {type(data).__name__}")
    return data


REQUIRED_ITEM_KEYS = {"prompt", "label", "param", "length", "ins_id", "param_id"}


def build_rows(task: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    budget = official_max_generate_tokens(task)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        missing = REQUIRED_ITEM_KEYS - set(item)
        if missing:
            raise ValueError(f"{task}[{idx}]: missing keys {sorted(missing)}")
        prompt = item["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{task}[{idx}]: empty prompt")
        rows.append({
            # (ins_id, param_id) is not unique within offset tasks (repeat across
            # bias), so scope the id by task + within-task row index.
            "id": f"{task}::{idx}",
            "prompt": prompt,
            "messages": [{"role": "user", "content": prompt}],
            "metadata": {
                "task": task,
                "label": item["label"],
                "param": item["param"],
                "length": item["length"],
                "ins_id": item["ins_id"],
                "param_id": item["param_id"],
                "max_generate_tokens": budget,
            },
        })
    return rows


def prepare(checkout: Path, out_dir: Path) -> Path:
    out_path = out_dir / "lifbench.jsonl"
    manifest_path = out_dir / "lifbench.manifest.json"
    if out_path.exists() or manifest_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing output: {out_path} / {manifest_path}"
        )

    all_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    per_task_counts: dict[str, int] = {}
    for task, expected_sha in TASK_FILES.items():
        items = read_verified_task(checkout, task, expected_sha)
        rows = build_rows(task, items)
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError(f"duplicate id: {row['id']}")
            seen_ids.add(row["id"])
        per_task_counts[task] = len(rows)
        all_rows.extend(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows)
    out_path.write_text(payload, encoding="utf-8")

    # Vendor the SHA-verified official scoring source into the snapshot so the
    # eval-run stage scores fully offline. lifbench_eval.py re-verifies these.
    vendor_dir = out_dir / SCORING_VENDOR_DIRNAME
    vendor_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_sha in SCORING_VENDOR_FILES.items():
        blob = read_verified_blob(checkout, f"evaluation/{name}", expected_sha)
        (vendor_dir / name).write_bytes(blob)

    manifest = {
        "dataset": "LIFBench",
        "license": LICENSE,
        "source_repo": REPO_URL,
        "source_commit": PINNED_COMMIT,
        "task_files": TASK_FILES,
        "per_task_counts": per_task_counts,
        "scoring_vendor_dir": SCORING_VENDOR_DIRNAME,
        "scoring_vendor_sha256": SCORING_VENDOR_FILES,
        "output": str(out_path),
        "output_sha256": sha256_bytes(payload.encode("utf-8")),
        "rows": len(all_rows),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUT_DIR),
        help="Directory for the prepared JSONL and manifest",
    )
    parser.add_argument(
        "--official-checkout",
        help="Path to an already-cloned upstream repo (skips network clone)",
    )
    args = parser.parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()

    if args.official_checkout:
        checkout = Path(args.official_checkout).expanduser().resolve()
        out_path = prepare(checkout, out_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="lifbench_clone_") as tmp:
            checkout = Path(tmp) / "repo"
            clone_pinned(checkout)
            out_path = prepare(checkout, out_dir)

    print(json.dumps({"status": "ok", "output": str(out_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)

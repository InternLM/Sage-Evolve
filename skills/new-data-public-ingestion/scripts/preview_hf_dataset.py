#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from huggingface_hub import HfApi

from manifest_utils import make_manifest, url_entry, write_manifest


def get_json(url: str, *, params: dict[str, Any] | None = None, token: str | None = None, timeout: int = 45) -> dict[str, Any]:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.get(url, params=params, headers=headers, timeout=timeout)
    payload: dict[str, Any] = {"status_code": r.status_code, "ok": r.ok, "url": r.url}
    if r.text:
        try:
            payload["json"] = r.json()
        except ValueError:
            payload["text_head"] = r.text[:500]
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--config", default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--length", type=int, default=5)
    p.add_argument("--token", default=None)
    p.add_argument("--output-jsonl", required=True, help="Write sampled rows as JSONL.")
    p.add_argument("--manifest", default=None, help="Defaults to <output-jsonl>.manifest.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=args.token)
    info = api.dataset_info(args.repo_id, revision=args.revision, token=args.token)
    resolved_revision = getattr(info, "sha", None) or args.revision
    card_data = getattr(info, "card_data", None)
    license_value = None
    if isinstance(card_data, dict):
        license_value = card_data.get("license")

    size_payload = get_json(
        "https://datasets-server.huggingface.co/size",
        params={"dataset": args.repo_id, **({"config": args.config} if args.config else {})},
        token=args.token,
    )
    size_json = size_payload.get("json") or {}
    configs = []
    splits = []
    estimated_bytes = None
    size_section = size_json.get("size", {}) or {}
    if "configs" in size_section:
        config_items = size_section.get("configs", []) or []
    elif "config" in size_section:
        config_items = [{**(size_section.get("config") or {}), "splits": size_section.get("splits", []) or []}]
    else:
        config_items = []
    for config_item in config_items:
        config_name = config_item.get("config")
        configs.append(config_name)
        for split_item in config_item.get("splits", []) or []:
            split_name = split_item.get("split")
            splits.append({"config": config_name, "split": split_name, "num_rows": split_item.get("num_rows")})
            if (not args.config or args.config == config_name) and (not args.split or args.split == split_name):
                estimated_bytes = (
                    split_item.get("num_bytes")
                    or split_item.get("num_bytes_parquet_files")
                    or split_item.get("num_bytes_original_files")
                    or estimated_bytes
                )

    rows = []
    rows_error = None
    if args.config and args.split:
        rows_payload = get_json(
            "https://datasets-server.huggingface.co/rows",
            params={
                "dataset": args.repo_id,
                "config": args.config,
                "split": args.split,
                "offset": 0,
                "length": args.length,
            },
            token=args.token,
            timeout=60,
        )
        if rows_payload["ok"]:
            rows = [item.get("row", item) for item in (rows_payload.get("json") or {}).get("rows", [])]
        else:
            rows_error = {k: rows_payload.get(k) for k in ["status_code", "text_head", "url"]}

    with out.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            f.write(
                json.dumps(
                    {
                        "row_id": str(idx),
                        "source": args.repo_id,
                        "revision": resolved_revision,
                        "config": args.config,
                        "split": args.split,
                        "row": row,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    risks = []
    if args.config and args.config not in configs:
        risks.append({"level": "high", "type": "missing_config", "message": f"Config {args.config!r} not found in dataset-server size response."})
    if args.split and not any(s["config"] == args.config and s["split"] == args.split for s in splits):
        risks.append({"level": "high", "type": "missing_split", "message": f"Split {args.split!r} not found for config {args.config!r}."})
    if rows_error:
        risks.append({"level": "medium", "type": "preview_unavailable", "message": json.dumps(rows_error, ensure_ascii=False)})

    manifest_path = Path(args.manifest) if args.manifest else out.with_suffix(out.suffix + ".manifest.json")
    manifest = make_manifest(
        artifact_type="profile",
        script="scripts/preview_hf_dataset.py",
        source={
            "platform": "huggingface",
            "id": args.repo_id,
            "url": f"https://huggingface.co/datasets/{args.repo_id}",
            "revision": resolved_revision,
            "config": args.config,
            "split": args.split,
            "license": license_value,
        },
        inputs=[url_entry(f"https://huggingface.co/datasets/{quote(args.repo_id, safe='/')}", "dataset_card")],
        outputs=[{"path": out.as_posix(), "role": "preview_jsonl"}],
        metrics={
            "preview_row_count": len(rows),
            "config_count": len([c for c in configs if c]),
            "split_count": len(splits),
            "estimated_bytes": estimated_bytes,
        },
        policy={"preview_only": True},
        risks=risks,
        details={"configs": configs, "splits": splits, "rows_error": rows_error},
    )
    write_manifest(manifest, manifest_path)
    print(json.dumps({"output": str(out), "rows": len(rows), "manifest": str(manifest_path), "risks": len(risks)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Redo the rollout stage for only the failed items of a prior run, reusing the
already-successful items, then re-judge and merge into a fresh immutable run.

This is deliberately distinct from ``rerun_judge.py``:

* ``rerun_judge.py``  (run_type="judge_only")  re-runs ONLY the judge stage
  against an existing ``rollouts.jsonl``.  It NEVER calls the rollout endpoint.
* ``redo_rollout.py`` (run_type="redo_rollout") RE-RUNS the rollout endpoint,
  but only for the items that did not succeed in a prior run.  Items that
  already succeeded are reused verbatim (no new API cost).  Freshly produced
  candidates are then judged, and everything is merged and re-scored.

Failure classification (per selected item):
* prior rollout status != "succeeded"            -> redo rollout AND judge
* prior rollout ok but judgment != "succeeded"   -> redo judge only (reuse rollout)
* both succeeded                                  -> reuse verbatim (redo_round=0)

Each freshly produced row is tagged ``redo_round`` (0 = reused from the source
run, >=1 = produced in that redo round) so the merged artifacts stay auditable.

Output naming: given a source run directory ``<name>/`` (which may itself be a
``<name>-redoK`` directory), the next round is written to a NEW sibling
directory ``<base>-redo<K+1>/`` where ``<base>`` is the source name with any
trailing ``-redo<digits>`` stripped.  ``mkdir(exist_ok=False)`` preserves the
immutability iron rule.

Modes:
* manual (default): perform exactly ONE redo round and stop.  No cap -- the
  operator may point ``--from`` at the new directory and run again as often as
  they like.
* auto (``--auto``): loop, each round redoing the still-failing subset of the
  previous round's output, writing an independent ``-redo<N>`` directory each
  time, until coverage is complete OR ``--max-rounds`` (hard cap 3) is reached.

Final status uses the ``partial`` convention: coverage==1.0 -> "succeeded";
some succeeded and some failed -> "partial" (with failed_count/failed_item_ids
and a "非完整对榜分" note); nothing succeeded -> "failed".  DiscoX and SummHay
are rejected -- they require their dedicated scripts.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402


MAX_AUTO_ROUNDS = 3  # hard cap for --auto (model-triggered) reruns
REDO_SUFFIX_RE = re.compile(r"-redo\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from", dest="source_dir", required=True,
        help="Prior run directory (contains run_manifest.json, rollouts.jsonl, judgments.jsonl)",
    )
    parser.add_argument(
        "--config",
        help="Shared config JSON (defaults to the path recorded in the source manifest)",
    )
    parser.add_argument(
        "--dataset-config",
        help="Dataset config JSON (defaults to the source manifest)",
    )
    parser.add_argument(
        "--rollout-config",
        help="Rollout config JSON (defaults to the source manifest)",
    )
    parser.add_argument("--secrets-config", help="Named API key JSON")
    parser.add_argument(
        "--auto", action="store_true",
        help="Automatically loop until complete or --max-rounds is reached (model mode).",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=MAX_AUTO_ROUNDS,
        help=f"Max redo rounds for --auto (default {MAX_AUTO_ROUNDS}, hard cap {MAX_AUTO_ROUNDS})",
    )
    parser.add_argument("--skip-model-check", action="store_true", help="Skip live model validation")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict) or not isinstance(value.get("item_id"), str):
                raise ValueError(f"{path}:{line_number}: expected an object with item_id")
            if value["item_id"] in seen:
                raise ValueError(f"{path}:{line_number}: duplicate item_id {value['item_id']!r}")
            seen.add(value["item_id"])
            rows.append(value)
    return rows


def resolve_config_paths(
    source_dir: Path, args: argparse.Namespace
) -> tuple[Path, Path | None, Path | None]:
    """Return (config_path, dataset_config_path, rollout_config_path), preferring
    CLI overrides and otherwise reading the paths recorded in the source run's
    manifest.  Each recorded artifact's SHA is verified against the file on disk
    so a redo cannot silently run against a changed config."""
    manifest_path = source_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"source run is missing run_manifest.json: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def pick(cli_value: str | None, block_key: str, required: bool) -> Path | None:
        if cli_value:
            return Path(cli_value).expanduser().resolve()
        block = manifest.get(block_key)
        if not block or not block.get("path"):
            if required:
                raise ValueError(
                    f"source manifest has no {block_key} path; pass it explicitly"
                )
            return None
        path = Path(block["path"]).expanduser().resolve()
        if not path.is_file():
            raise ValueError(
                f"{block_key} recorded in source manifest is gone: {path}; pass it explicitly"
            )
        recorded = block.get("sha256")
        if recorded and se.sha256_file(path) != recorded:
            raise ValueError(
                f"{block_key} at {path} changed since the source run "
                f"(sha mismatch); refusing to redo against a mutated config"
            )
        return path

    config_path = pick(args.config, "config", required=True)
    dataset_config_path = pick(args.dataset_config, "dataset_config", required=False)
    rollout_config_path = pick(args.rollout_config, "rollout_config", required=False)
    return config_path, dataset_config_path, rollout_config_path


def build_config(
    config_path: Path,
    dataset_config_path: Path | None,
    rollout_config_path: Path | None,
) -> tuple[dict[str, Any], str, Path]:
    """Reconstruct the resolved config exactly as self_eval.execute() does."""
    base = se.load_config(config_path)
    if dataset_config_path is None:
        raise ValueError("a dataset config is required (none in manifest, none passed)")
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id == "DiscoX":
        raise ValueError(
            "DiscoX must be handled with scripts/discox_metric_s.py; "
            "redo_rollout.py is not paper-compatible for it"
        )
    if dataset_id == "SummHay":
        raise ValueError(
            "SummHay redo must be handled inside scripts/summhay_run.py "
            "(per-run failed-sample redo); redo_rollout.py is not paper-compatible for it"
        )
    if dataset_id == "LIFBench":
        raise ValueError(
            "LIFBench redo must be handled with scripts/lifbench_run.py "
            "(official per-task rollout + rule-based ARS scoring); "
            "redo_rollout.py is not paper-compatible for it"
        )
    if dataset_id == "LongGenBench":
        raise ValueError(
            "LongGenBench redo must be handled with scripts/longgenbench_run.py "
            "(per-run failed-sample redo with the official check-based scorer); "
            "redo_rollout.py is not paper-compatible for it"
        )
    if dataset_id == "CodeMMLU":
        raise ValueError(
            "CodeMMLU redo must be handled with scripts/codemmlu_run.py "
            "(--resume-from / --max-redo-rounds); redo_rollout.py does not score it"
        )
    if not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError(f"dataset {dataset_id!r} is disabled or not allowlisted")
    if rollout_config_path is not None:
        config, _mode = se.load_rollout_config(rollout_config_path, config)
    if config.get("rollout") is None or config.get("judge") is None:
        raise ValueError("resolved config needs both rollout and judge settings")
    return config, dataset_id, input_path


def next_redo_dir(source_dir: Path) -> Path:
    """Compute the next '-redo<N>' sibling directory for a source run dir."""
    base_name = REDO_SUFFIX_RE.sub("", source_dir.name)
    parent = source_dir.parent
    highest = 0
    for sibling in parent.glob(f"{base_name}-redo*"):
        m = re.search(r"-redo(\d+)$", sibling.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return parent / f"{base_name}-redo{highest + 1}"


def status_for(valid_count: int, total: int) -> str:
    if valid_count == total:
        return "succeeded"
    if valid_count > 0:
        return "partial"
    return "failed"


def redo_one_round(
    *,
    source_dir: Path,
    config: dict[str, Any],
    dataset_id: str,
    input_path: Path,
    round_index: int,
    rollout_secret: str | None,
    judge_secret: str | None,
    all_secrets: list[str],
    config_path: Path,
    dataset_config_path: Path | None,
    rollout_config_path: Path | None,
) -> tuple[Path, dict[str, Any]]:
    """Perform ONE redo round: reuse the source run's successful items, redo the
    failed ones (rollout+judge, or judge-only), merge, and write a new
    '-redo<N>' directory.  Returns (output_dir, eval_record)."""
    source_rollouts = read_jsonl(source_dir / "rollouts.jsonl")
    source_judgments = read_jsonl(source_dir / "judgments.jsonl")

    # Rebuild the deterministic selection so item order/identity matches the run.
    source_rows = se.load_rows(
        input_path,
        config["fields"],
        require_judge_prompt=config["judge"]["input_mode"] == "prompt_answer_reference",
        judge_prompt_from=config["judge"]["judge_prompt_from"],
        rollout_prompt_template=config["rollout"].get("prompt_template"),
        require_translation_fields=config["judge"]["input_mode"] == "translation_source_reference",
        metadata_fields=config["metadata_fields"],
        metadata_optional_fields=config["metadata_optional_fields"],
    )
    selected = se.select_rows(
        source_rows, config["sampling"]["max_samples"], config["sampling"]["seed"]
    )
    source_by_id = {row["item_id"]: row for row in selected}

    prior_rollout = {r["item_id"]: r for r in source_rollouts}
    prior_judgment = {j["item_id"]: j for j in source_judgments}

    missing = [row["item_id"] for row in selected if row["item_id"] not in prior_rollout]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"source run is missing {len(missing)} selected items in rollouts.jsonl: {preview}"
        )

    # Classify each selected item.
    redo_rollout_ids: list[str] = []
    redo_judge_only_ids: list[str] = []
    for row in selected:
        iid = row["item_id"]
        r_ok = prior_rollout[iid].get("status") == "succeeded"
        j_ok = prior_judgment.get(iid, {}).get("status") == "succeeded"
        if j_ok and r_ok:
            continue
        if r_ok:
            redo_judge_only_ids.append(iid)
        else:
            redo_rollout_ids.append(iid)

    output_dir = next_redo_dir(source_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    _t_total0 = time.monotonic()
    manifest_path = output_dir / "run_manifest.json"
    rollout_path = output_dir / "rollouts.jsonl"
    judgment_path = output_dir / "judgments.jsonl"
    eval_path = output_dir / "eval_record.json"

    _redo_total = len(redo_rollout_ids) + len(redo_judge_only_ids)
    _progress = se.ProgressLog(
        output_dir / "progress.log", _redo_total, dataset_id,
        config["rollout"].get("model"), se.endpoint_host(config["rollout"]["api_base"]),
        config["judge"].get("model"), se.endpoint_host(config["judge"]["api_base"]),
        total_note=f"(redo \u7b2c {round_index} \u8f6e\uff1a\u8865 {_redo_total} \u6761\u5931\u8d25\u6837\u672c)",
    )

    distribution = config["distribution"]

    # --- redo rollout for the rollout-failed subset ---
    rollout_seconds: float | None = None
    fresh_rollouts: dict[str, dict[str, Any]] = {}
    if redo_rollout_ids:
        redo_rows = [source_by_id[i] for i in redo_rollout_ids]
        _t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=".pdp-redo-rollout-", dir=output_dir) as work_root:
            def _redo_rollout_op(row: dict[str, Any]) -> dict[str, Any]:
                _t = time.monotonic()
                res = se.run_rollout(row, config["rollout"], rollout_secret, all_secrets)
                _progress.item_done(
                    "rollout", res.get("item_id", row.get("item_id")),
                    res.get("status") == "succeeded", time.monotonic() - _t,
                    f"redo{round_index}",
                )
                return res

            produced = se.pdp_parallel_map(
                redo_rows,
                work_dir=Path(work_root) / "rollouts",
                num_processes=distribution["num_processes"],
                batch_size=distribution["batch_size"],
                max_workers=config["rollout"]["max_workers"],
                operation=_redo_rollout_op,
            )
        rollout_seconds = round(time.monotonic() - _t0, 3)
        fresh_rollouts = {r["item_id"]: r for r in produced}

    # --- assemble the merged rollout set (reused + freshly produced) ---
    merged_rollouts: list[dict[str, Any]] = []
    for row in selected:
        iid = row["item_id"]
        if iid in fresh_rollouts:
            r = dict(fresh_rollouts[iid])
            r["redo_round"] = round_index
        else:
            r = dict(prior_rollout[iid])
            r.setdefault("redo_round", 0)
        merged_rollouts.append(r)
    merged_rollout_by_id = {r["item_id"]: r for r in merged_rollouts}

    # --- redo judge for: freshly re-rolled items + judge-only-failed items ---
    judge_ids = list(redo_rollout_ids) + list(redo_judge_only_ids)
    judge_seconds = 0.0
    fresh_judgments: dict[str, dict[str, Any]] = {}
    if judge_ids:
        paired = [
            {"source": source_by_id[i], "rollout": merged_rollout_by_id[i]}
            for i in judge_ids
        ]
        _t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=".pdp-redo-judge-", dir=output_dir) as work_root:
            def _redo_judge_op(item: dict[str, Any]) -> dict[str, Any]:
                _t = time.monotonic()
                res = se.run_judge(
                    item["source"], item["rollout"], config["judge"],
                    judge_secret, all_secrets, config["evaluation_method"],
                )
                _progress.item_done(
                    "judge", res.get("item_id", item["source"].get("item_id")),
                    res.get("status") == "succeeded", time.monotonic() - _t,
                    f"redo{round_index}",
                )
                return res

            produced = se.pdp_parallel_map(
                paired,
                work_dir=Path(work_root) / "judgments",
                num_processes=distribution["num_processes"],
                batch_size=distribution["batch_size"],
                max_workers=config["judge"]["max_workers"],
                operation=_redo_judge_op,
            )
        judge_seconds = round(time.monotonic() - _t0, 3)
        fresh_judgments = {j["item_id"]: j for j in produced}

    merged_judgments: list[dict[str, Any]] = []
    for row in selected:
        iid = row["item_id"]
        if iid in fresh_judgments:
            j = dict(fresh_judgments[iid])
            j["redo_round"] = round_index
        else:
            j = dict(prior_judgment[iid])
            j.setdefault("redo_round", 0)
        merged_judgments.append(j)

    se.write_jsonl(rollout_path, merged_rollouts)
    se.write_jsonl(judgment_path, merged_judgments)

    # --- score exactly like execute(), but with the partial convention ---
    valid = [row["judgment"] for row in merged_judgments if row["status"] == "succeeded"]
    total = len(selected)
    complete = len(valid) == total
    metric_scores = [item["metric_score"] for item in valid if "metric_score" in item]
    breakdowns = (
        se.metric_breakdowns(selected, merged_judgments)
        if len(metric_scores) == len(valid) and metric_scores
        else None
    )
    failed_ids = [row["item_id"] for row in merged_judgments if row["status"] != "succeeded"]
    reused_count = sum(1 for r in merged_rollouts if r.get("redo_round", 0) == 0)
    reran_count = total - reused_count
    total_seconds = round(time.monotonic() - _t_total0, 3)

    manifest = {
        "schema_version": "1.0",
        "created_at": se.utc_now(),
        "status": "running",
        "run_type": "redo_rollout",
        "redo_round": round_index,
        "source_run": str(source_dir),
        "reused_items": reused_count,
        "reran_items": reran_count,
        "redo_rollout_ids": redo_rollout_ids,
        "redo_judge_only_ids": redo_judge_only_ids,
        "dataset_id": dataset_id,
        "input": {
            "path": str(input_path),
            "sha256": se.sha256_file(input_path),
            "total_rows": len(source_rows),
            "selected_count": total,
            "selected_ids": [row["item_id"] for row in selected],
        },
        "config": {"path": str(config_path), "sha256": se.sha256_file(config_path)},
        "rollout": se.public_endpoint(config["rollout"]),
        "judge": se.public_endpoint(config["judge"]),
        "evaluation_method": config["evaluation_method"],
        "sampling": config["sampling"],
        "distribution": distribution,
        "judge_is_independent": config["rollout"].get("model") != config["judge"]["model"],
    }
    if dataset_config_path is not None:
        manifest["dataset_config"] = {
            "path": str(dataset_config_path),
            "sha256": se.sha256_file(dataset_config_path),
        }
    if rollout_config_path is not None:
        manifest["rollout_config"] = {
            "path": str(rollout_config_path),
            "sha256": se.sha256_file(rollout_config_path),
        }
    se.write_json(manifest_path, manifest)

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status_for(len(valid), total),
        "run_type": "redo_rollout",
        "redo_round": round_index,
        "source_run": str(source_dir),
        "dataset_id": dataset_id,
        "selected_items": total,
        "reused_items": reused_count,
        "reran_items": reran_count,
        "rollout_requests": len(redo_rollout_ids),
        "judge_requests": (
            sum(len(row.get("request") or []) for row in merged_judgments)
            if config["evaluation_method"] in {"ifmtbench", "writingbench"}
            else sum(row["status"] == "succeeded" for row in merged_judgments)
            if config["evaluation_method"] == "multichallenge"
            else sum(row["status"] == "succeeded" for row in merged_rollouts)
        ),
        "successful_rollouts": sum(row["status"] == "succeeded" for row in merged_rollouts),
        "successful_judgments": len(valid),
        "rollout_failures": sum(row["status"] != "succeeded" for row in merged_rollouts),
        "judge_failures": sum(row["status"] != "succeeded" for row in merged_judgments),
        "failed_count": total - len(valid),
        "failed_item_ids": failed_ids,
        "coverage": len(valid) / total if total else None,
        "pass_rate": (
            sum(item["passed"] for item in valid) / total
            if total and config["judge"]["pass_threshold"] is not None
            else None
        ),
        "mean_score": (sum(item["score"] for item in valid) / total) if total else None,
        "metric_name": (valid[0].get("metric_name") if metric_scores else None),
        "mean_metric_score": (
            sum(metric_scores) / total
            if len(metric_scores) == len(valid) and metric_scores
            else None
        ),
        "metric_breakdowns": breakdowns,
        "metric_macro_average": (
            se.multichallenge_macro_average(breakdowns)
            if config["evaluation_method"] == "multichallenge"
            else None
        ),
        "pass_threshold": config["judge"]["pass_threshold"],
        "judge_is_independent": manifest["judge_is_independent"],
        "note": (
            None if complete
            else f"非完整对榜分：{total - len(valid)}/{total} 条失败，"
                 f"分数基于 {len(valid)} 条成功样本（redo 第 {round_index} 轮）"
        ),
        "timing": {
            "rollout_seconds": rollout_seconds,
            "judge_seconds": judge_seconds,
            "total_seconds": total_seconds,
        },
        "usage": {
            "tested_api": {
                "role": "candidate_rollout",
                "model": config["rollout"].get("model"),
                "endpoint": config["rollout"].get("api_base"),
                **se.sum_api_usage(merged_rollouts),
            },
            "judge": {
                "role": "llm_judge",
                "model": config["judge"].get("model"),
                "endpoint": config["judge"].get("api_base"),
                **se.sum_api_usage(merged_judgments),
            },
        },
        "artifacts": {
            "run_manifest": str(manifest_path),
            "source_run": str(source_dir),
            "rollouts": str(rollout_path),
            "judgments": str(judgment_path),
        },
    }
    manifest["status"] = record["status"]
    se.write_json(manifest_path, manifest)
    se.write_json(eval_path, record)
    _progress.footer(record)
    return output_dir, record


def auto_redo_dir(
    *,
    source_dir: Path,
    config: dict[str, Any],
    dataset_id: str,
    input_path: Path,
    rollout_secret: str | None,
    judge_secret: str | None,
    all_secrets: list[str],
    config_path: Path,
    dataset_config_path: Path | None,
    rollout_config_path: Path | None,
    auto: bool = True,
    max_rounds: int = MAX_AUTO_ROUNDS,
) -> tuple[dict[str, Any], list[str]]:
    """Run one (manual) or up to ``max_rounds`` (auto) redo rounds off
    ``source_dir``.  Each round redoes the still-failing subset of the previous
    round's output into a fresh ``-redo<N>`` sibling directory, stopping when
    coverage is complete or the round budget is exhausted.  Returns
    ``(final_record, produced_dirs)`` where ``produced_dirs`` lists each
    ``-redo<N>`` directory that was created (in order).

    This is the shared auto-loop used by both ``main()`` (the ``--auto`` CLI)
    and ``self_eval.run_average`` (auto-redo of a failing multi-run cycle).
    """
    rounds = max_rounds if auto else 1
    current_source = source_dir
    last_record: dict[str, Any] | None = None
    produced_dirs: list[str] = []
    # Determine the starting round index from the source dir name.
    start_match = re.search(r"-redo(\d+)$", source_dir.name)
    round_index = (int(start_match.group(1)) if start_match else 0) + 1

    for _ in range(rounds):
        out_dir, record = redo_one_round(
            source_dir=current_source,
            config=config,
            dataset_id=dataset_id,
            input_path=input_path,
            round_index=round_index,
            rollout_secret=rollout_secret,
            judge_secret=judge_secret,
            all_secrets=all_secrets,
            config_path=config_path,
            dataset_config_path=dataset_config_path,
            rollout_config_path=rollout_config_path,
        )
        produced_dirs.append(str(out_dir))
        last_record = record
        if record["status"] == "succeeded":
            break
        current_source = out_dir
        round_index += 1

    assert last_record is not None
    return last_record, produced_dirs


def main() -> int:
    args = parse_args()
    source_dir = Path(args.source_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise ValueError(f"--from is not a directory: {source_dir}")
    for name in ("rollouts.jsonl", "judgments.jsonl"):
        if not (source_dir / name).is_file():
            raise ValueError(f"source run is missing {name}: {source_dir / name}")
    if args.max_rounds < 1:
        raise ValueError("--max-rounds must be positive")
    max_rounds = args.max_rounds
    if args.auto and max_rounds > MAX_AUTO_ROUNDS:
        raise ValueError(f"--auto is capped at {MAX_AUTO_ROUNDS} rounds")

    config_path, dataset_config_path, rollout_config_path = resolve_config_paths(source_dir, args)
    config, dataset_id, input_path = build_config(
        config_path, dataset_config_path, rollout_config_path
    )
    if not input_path.is_file():
        raise ValueError(f"input is not a file: {input_path}")

    secrets_path = (
        Path(args.secrets_config).expanduser().resolve()
        if args.secrets_config
        else SCRIPT_DIR.parent / "configs" / "secrets.json"
    )
    uses_secrets_config = any(
        settings.get("api_key_config")
        for settings in (config["rollout"], config["judge"])
    )
    configured_api_keys = (
        se.load_secrets_config(secrets_path)
        if (args.secrets_config or uses_secrets_config)
        else {}
    )
    rollout_secret = se.get_secret(config["rollout"], configured_api_keys)
    judge_secret = se.get_secret(config["judge"], configured_api_keys)
    all_secrets = [v for v in (rollout_secret, judge_secret) if v]
    if not args.skip_model_check:
        se.validate_model(config["rollout"], rollout_secret, all_secrets)
        if config["judge"].get("protocol") != "gemini_generate_content":
            se.validate_model(config["judge"], judge_secret, all_secrets)

    last_record, produced_dirs = auto_redo_dir(
        source_dir=source_dir,
        config=config,
        dataset_id=dataset_id,
        input_path=input_path,
        rollout_secret=rollout_secret,
        judge_secret=judge_secret,
        all_secrets=all_secrets,
        config_path=config_path,
        dataset_config_path=dataset_config_path,
        rollout_config_path=rollout_config_path,
        auto=args.auto,
        max_rounds=max_rounds,
    )
    summary = {
        "status": last_record["status"],
        "coverage": last_record["coverage"],
        "failed_count": last_record["failed_count"],
        "rounds_run": len(produced_dirs),
        "auto": args.auto,
        "produced_dirs": produced_dirs,
        "eval_record": last_record["artifacts"]["run_manifest"].replace(
            "run_manifest.json", "eval_record.json"
        ),
    }
    if last_record.get("metric_macro_average") is not None:
        summary["metric_macro_average"] = last_record["metric_macro_average"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if last_record["status"] == "succeeded" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

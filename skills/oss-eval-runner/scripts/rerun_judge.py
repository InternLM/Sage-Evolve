#!/usr/bin/env python3
"""Re-run only the judge stage against an existing rollout artifact.

This intentionally never calls the rollout endpoint.  It is useful when a
judge prompt/model is changed and the already generated candidates should be
scored again without paying for (or changing) the rollout stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared config JSON")
    parser.add_argument("--dataset-config", required=True, help="Dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", help="New immutable run directory; defaults to ./self-eval_results/eval_report/<dataset>/<model>-<date>-v<N>")
    parser.add_argument("--secrets-config", help="Named API key JSON")
    parser.add_argument("--limit", type=int, help="Optional smoke-test limit after configured sampling")
    parser.add_argument("--judge-max-workers", type=int, help="Override concurrent judge workers for this run")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter; defaults to selected item count")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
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


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    rollouts_path = Path(args.rollouts).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    )
    for path in (config_path, dataset_config_path, rollouts_path):
        if not path.is_file():
            raise ValueError(f"file is not present: {path}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.judge_max_workers is not None and args.judge_max_workers < 1:
        raise ValueError("--judge-max-workers must be positive")

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id == "DiscoX":
        raise ValueError(
            "DiscoX must be rejudged with scripts/discox_metric_s.py, "
            "which implements the official multi-stage Metric-S workflow; "
            "the generic rerun_judge.py is not paper-compatible"
        )
    if dataset_id == "SummHay":
        raise ValueError(
            "SummHay must be rejudged with scripts/summhay_run.py, "
            "which runs the official per-insight GPT-4o coverage + "
            "citation-F1 scorer (3-run average); the generic rerun_judge.py "
            "is not paper-compatible"
        )
    if dataset_id == "DiverseSumm":
        raise ValueError(
            "DiverseSumm must be rejudged with scripts/diversesumm_eval.py, "
            "which builds the official per-story Coverage-Likert judge prompt "
            "verbatim from the checksummed prompt-figure text; the generic "
            "rerun_judge.py is not paper-compatible"
        )
    if dataset_id == "LIFBench":
        raise ValueError(
            "LIFBench must be rescored with scripts/lifbench_eval.py, which "
            "runs the official rule-based ARS scorer (no LLM judge); the "
            "generic rerun_judge.py is not paper-compatible"
        )
    if dataset_id == "LongGenBench":
        raise ValueError(
            "LongGenBench must be rescored with scripts/longgenbench_eval.py, "
            "which runs the official per-check yes/no scorer (Llama-3.3-70B, "
            "3-shot); the generic rerun_judge.py cannot express its per-item "
            "check calls"
        )
    if dataset_id == "CodeMMLU":
        raise ValueError(
            "CodeMMLU must be rescored with scripts/codemmlu_eval.py, which runs "
            "the official rule-based answer-letter extraction; there is no LLM "
            "judge for the generic rerun_judge.py to re-run"
        )
    if not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError(f"dataset {dataset_id!r} is disabled or not allowlisted")
    if config.get("judge") is None:
        raise ValueError("dataset config has no judge settings")
    if args.judge_max_workers is not None:
        config["judge"]["max_workers"] = args.judge_max_workers
    if not input_path.is_file():
        raise ValueError(f"input is not a file: {input_path}")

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
    selected = se.select_rows(source_rows, config["sampling"]["max_samples"], config["sampling"]["seed"])
    if args.limit is not None:
        selected = selected[: args.limit]

    old_rollouts = read_jsonl(rollouts_path)
    rollout_by_id = {row["item_id"]: row for row in old_rollouts}
    missing = [row["item_id"] for row in selected if row["item_id"] not in rollout_by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"existing rollout artifact is missing {len(missing)} selected items: {preview}")
    paired = [{"source": row, "rollout": rollout_by_id[row["item_id"]]} for row in selected]

    secrets_path = (
        Path(args.secrets_config).expanduser().resolve()
        if args.secrets_config
        else SCRIPT_DIR.parent / "configs" / "secrets.json"
    )
    configured_keys = se.load_secrets_config(secrets_path)
    judge_secret = se.get_secret(config["judge"], configured_keys)
    all_secrets = [judge_secret] if judge_secret else []

    if output_dir is None:
        output_dir = se.default_output_dir(dataset_id, config['rollout'].get('model'))
    output_dir.mkdir(parents=True, exist_ok=False)
    _t_total0 = time.monotonic()
    manifest_path = output_dir / "run_manifest.json"
    judgments_path = output_dir / "judgments.jsonl"
    eval_path = output_dir / "eval_record.json"
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": se.utc_now(),
        "status": "running",
        "run_type": "judge_only",
        "rollout_reused": True,
        "dataset_id": dataset_id,
        "input": {
            "path": str(input_path),
            "sha256": se.sha256_file(input_path),
            "total_rows": len(source_rows),
            "selected_count": len(selected),
            "selected_ids": [row["item_id"] for row in selected],
        },
        "config": {"path": str(config_path), "sha256": se.sha256_file(config_path)},
        "dataset_config": {
            "path": str(dataset_config_path),
            "sha256": se.sha256_file(dataset_config_path),
        },
        "source_rollouts": {
            "path": str(rollouts_path),
            "sha256": se.sha256_file(rollouts_path),
            "rows": len(old_rollouts),
            "successful": sum(row.get("status") == "succeeded" for row in old_rollouts),
        },
        "rollout": se.public_endpoint(config["rollout"]),
        "judge": se.public_endpoint(config["judge"]),
        "evaluation_method": config["evaluation_method"],
        "sampling": config["sampling"],
        "distribution": config["distribution"],
        "judge_is_independent": config["rollout"].get("model") != config["judge"]["model"],
    }
    se.write_json(manifest_path, manifest)

    _progress_total = args.progress_total if getattr(args, "progress_total", None) else len(selected)
    _progress_path = (
        Path(args.progress_file).expanduser()
        if getattr(args, "progress_file", None) else output_dir / "progress.log"
    )
    _run_label = getattr(args, "run_label", None)
    _progress = se.ProgressLog(
        _progress_path, _progress_total, dataset_id,
        config["rollout"].get("model"), se.endpoint_host(config["rollout"]["api_base"]),
        config["judge"].get("model"), se.endpoint_host(config["judge"]["api_base"]),
        total_note="(judge-only rerun)",
    )

    def _judge_op(item: dict[str, Any]) -> dict[str, Any]:
        _t0 = time.monotonic()
        res = se.run_judge(
            item["source"], item["rollout"], config["judge"], judge_secret, all_secrets,
            config["evaluation_method"],
        )
        _progress.item_done(
            "judge", res.get("item_id", item["source"].get("item_id")),
            res.get("status") == "succeeded", time.monotonic() - _t0, _run_label,
        )
        return res

    distribution = config["distribution"]
    judge_max_workers = config["judge"]["max_workers"]
    _t_judge0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".pdp-judge-only-", dir=output_dir) as work_root:
        judgments = se.pdp_parallel_map(
            paired,
            work_dir=Path(work_root) / "judgments",
            num_processes=distribution["num_processes"],
            batch_size=distribution["batch_size"],
            max_workers=judge_max_workers,
            operation=_judge_op,
        )
    judge_seconds = round(time.monotonic() - _t_judge0, 3)
    se.write_jsonl(judgments_path, judgments)

    valid = [row["judgment"] for row in judgments if row.get("status") == "succeeded"]
    metric_scores = [item["metric_score"] for item in valid if "metric_score" in item]
    total = len(selected)
    successful_rollouts = sum(item["rollout"].get("status") == "succeeded" for item in paired)
    complete = len(valid) == total
    record: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "succeeded" if complete else ("partial" if len(valid) > 0 else "failed"),
        "run_type": "judge_only",
        "rollout_reused": True,
        "dataset_id": dataset_id,
        "selected_items": total,
        "failed_count": total - len(valid),
        "failed_item_ids": [j["item_id"] for j in judgments if j.get("status") != "succeeded"],
        "rollout_requests": 0,
        "judge_requests": (
            sum(len(row.get("request") or []) for row in judgments)
            if config["evaluation_method"] == "ifmtbench"
            else successful_rollouts
        ),
        "successful_rollouts": successful_rollouts,
        "successful_judgments": len(valid),
        "rollout_failures": total - successful_rollouts,
        "judge_failures": sum(row.get("status") != "succeeded" for row in judgments),
        "coverage": len(valid) / total if total else None,
        "pass_rate": None,
        # D1: denominator = total (constant); failed judgments count as 0.
        "mean_score": sum(item["score"] for item in valid) / total if total else None,
        "metric_name": valid[0].get("metric_name") if metric_scores else None,
        "mean_metric_score": sum(metric_scores) / total if metric_scores and total else None,
        "metric_breakdowns": se.metric_breakdowns(selected, judgments) if metric_scores else None,
        "metric_macro_average": (
            se.multichallenge_macro_average(
                se.metric_breakdowns(selected, judgments) if metric_scores else None
            )
            if config["evaluation_method"] == "multichallenge"
            else None
        ),
        "pass_threshold": config["judge"]["pass_threshold"],
        "note": None if complete else (
            f"\u975e\u5b8c\u6574\u5bf9\u699c\u5206\uff1a{total - len(valid)}/{total} \u6761\u5931\u8d25\uff0c"
            f"\u5206\u6570\u57fa\u4e8e {len(valid)} \u6761\u6210\u529f\u6837\u672c"
            if len(valid) > 0 else "\u5168\u90e8\u5931\u8d25"
        ),
        "judge_model": config["judge"]["model"],
        "judge_is_independent": manifest["judge_is_independent"],
        "timing": {
            "rollout_seconds": None,
            "judge_seconds": judge_seconds,
            "total_seconds": round(time.monotonic() - _t_total0, 3),
        },
        "usage": {
            "tested_api": {
                "role": "candidate_rollout",
                "model": config["rollout"].get("model"),
                "endpoint": config["rollout"].get("api_base"),
                **se.sum_api_usage(old_rollouts),
            },
            "judge": {
                "role": "llm_judge",
                "model": config["judge"].get("model"),
                "endpoint": config["judge"].get("api_base"),
                **se.sum_api_usage(judgments),
            },
        },
        "artifacts": {
            "run_manifest": str(manifest_path),
            "source_rollouts": str(rollouts_path),
            "judgments": str(judgments_path),
        },
    }
    manifest["status"] = record["status"]
    manifest["result"] = {
        "successful_judgments": len(valid),
        "judge_failures": record["judge_failures"],
        "coverage": record["coverage"],
        "mean_metric_score": record["mean_metric_score"],
    }
    se.write_json(manifest_path, manifest)
    se.write_json(eval_path, record)
    _progress.footer(record)
    summary = {"status": record["status"], "eval_record": str(eval_path)}
    if record.get("metric_macro_average") is not None:
        summary["metric_macro_average"] = record["metric_macro_average"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if complete else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

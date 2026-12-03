#!/usr/bin/env python3
"""Score existing LIFBench rollouts with the official rule-based ARS pipeline.

LIFBench (ACL 2025, arXiv:2411.07037; repo SheldonWu0327/LIFBench-2024, MIT,
pinned commit adb554da3019f14ab0014f81b72f219260c0b42d) is scored **100%%
deterministically by Python rules — there is NO LLM judge anywhere**. This
dedicated scorer therefore makes zero judge network calls; it loads the official
scoring source (``EvaluateFunc.py`` rubric functions + ``ARS_Scores.py`` rubric
weights) that ``prepare_lifbench.py`` vendored — SHA-verified — into the prepared
snapshot, re-verifies the checksums, and applies the mapped rubric function to
each candidate output exactly as ``evaluation/Evaluator.py`` does upstream.

Two-stage flow (mirrors the SummHay dedicated script): candidate outputs are
produced by ``lifbench_run.py`` (which sets the official per-task
``max_generate_tokens``) into ``rollouts.jsonl``; this script consumes that plus
the checksummed prepared snapshot (which carries per-item ``label``/``param``)
and emits ``run_manifest.json`` / ``judgments.jsonl`` / ``eval_record.json``.

Aggregation is ported from ``Evaluator.get_total_score_df``:
  * ARS_t (per task) = mean of the item ``total_score`` (already normalized 0..1)
  * ARS_overall wavg = Sum_t (w_t * ARS_t), w_t = task_total_pts / Sum(task_total_pts)
  * avg = unweighted mean over tasks
  * by-length breakdown = mean grouped by (task, length)
IFS (paper Eq. 6, coefficient of variation) is computed as a **secondary** figure
over the Expression (ins_id) / Variable (param_id) / Length dimensions — labelled
as our computation from the paper formula (no reusable IFS code ships upstream).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402


PINNED_COMMIT = "adb554da3019f14ab0014f81b72f219260c0b42d"
SCORING_VENDOR_DIRNAME = "lifbench_scoring_vendor"
# Must match prepare_lifbench.SCORING_VENDOR_FILES (content at PINNED_COMMIT).
SCORING_VENDOR_SHA256 = {
    "EvaluateFunc.py": "3a940b12273b482c0c597e423994a2b7a2b2e2cf5cf2abe5a6b9508d432f84a0",
    "ARS_Scores.py": "9dbb70164c00ba27df2f0fdc45c70bfcea7a1af1fd642cc9efd9f8044b07382e",
}

# Task -> EvaluateFunc function name (verbatim from Evaluator.func_map).
FUNC_MAP_NAMES = {
    "onedoc-repeat": "judge_onedoc_repeat",
    "onedoc-qa": "judge_onedoc_qa",
    "onedoc-extract": "judge_onedoc_extract",
    "list-single_query_id": "judge_label_equal_output",
    "list-multi_query_id": "judge_labels_equal_outputs",
    "list-offset_query_id": "judge_label_equal_output",
    "list-offset_query_element": "judge_label_equal_output",
    "list-blur_offset_query_id": "judge_list_input_blur_offset_query",
    "list-blur_offset_query_element": "judge_list_input_blur_offset_query",
    "multidoc-batch_label": "judge_multidoc_batch_label",
    "multidoc-find_dup_text": "judge_multidoc_find_dup_text",
}
TASK_ORDER = list(FUNC_MAP_NAMES.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="LIFBench dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", help="New output directory; defaults to ./self-eval_results/eval_report/<dataset>/<model>-<date>-v<N>")
    parser.add_argument("--vendor-dir", help="Override path to the vendored scoring source dir (defaults to <prepared-input-dir>/lifbench_scoring_vendor)")
    parser.add_argument("--limit", type=int, help="Score only the first N selected rows")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter; defaults to selected item count")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # ARS_Scores/EvaluateFunc are self-contained; register so intra-module refs work.
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def load_scoring(vendor_dir: Path) -> tuple[dict[str, Callable], Any, dict[str, str]]:
    """Load + SHA-verify the vendored official scoring source.

    Returns (task->function map, ScoreTools instance, {file: origin})."""
    origins: dict[str, str] = {}
    for name, expected_sha in SCORING_VENDOR_SHA256.items():
        path = vendor_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"vendored scoring source missing: {path}")
        digest = sha256_bytes(path.read_bytes())
        if digest != expected_sha:
            raise ValueError(
                f"{name}: scoring source checksum mismatch: expected {expected_sha}, got {digest}"
            )
        origins[name] = str(path)
    ars = _load_module("lifbench_ars_scores", vendor_dir / "ARS_Scores.py")
    evalfunc = _load_module("lifbench_evaluate_func", vendor_dir / "EvaluateFunc.py")
    func_map: dict[str, Callable] = {}
    for task, fn_name in FUNC_MAP_NAMES.items():
        fn = getattr(evalfunc, fn_name, None)
        if fn is None:
            raise ValueError(f"vendored EvaluateFunc.py is missing {fn_name}")
        func_map[task] = fn
    score_tools = ars.ScoreTools()
    return func_map, score_tools, origins


def read_jsonl(path: Path, id_field: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = str(row.get(id_field, ""))
            if not item_id or item_id in seen:
                raise ValueError(f"{path}:{number}: missing or duplicate {id_field}")
            seen.add(item_id)
            rows.append(row)
    return rows


def build_output_dict(source: dict[str, Any], candidate: str) -> dict[str, Any]:
    """Reconstruct the dict the official EvaluateFunc functions expect.

    Upstream each item is a dict with keys prompt/label/param/length/ins_id/
    param_id plus the model 'output'. The prepared snapshot keeps those under
    metadata; flatten them back to the upstream shape.
    """
    meta = source["metadata"]
    return {
        "prompt": source["prompt"],
        "label": meta["label"],
        "param": meta["param"],
        "length": meta["length"],
        "ins_id": meta["ins_id"],
        "param_id": meta["param_id"],
        "output": candidate,
    }


def score_one(
    source: dict[str, Any], rollout: dict[str, Any], func_map: dict[str, Callable]
) -> dict[str, Any]:
    item_id = str(source["id"])
    meta = source["metadata"]
    task = meta["task"]
    candidate = rollout.get("candidate")
    if rollout.get("status") != "succeeded" or not isinstance(candidate, str):
        return {"item_id": item_id, "task": task, "status": "failed", "error": "source rollout failed"}
    fn = func_map.get(task)
    if fn is None:
        return {"item_id": item_id, "task": task, "status": "failed", "error": f"no scorer for task {task}"}
    output_dict = build_output_dict(source, candidate)
    try:
        score_dict = fn(output_dict)
    except Exception as exc:  # a rubric function raised on a malformed candidate
        return {
            "item_id": item_id, "task": task, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    total = score_dict.get("total_score")
    if not isinstance(total, (int, float)):
        return {"item_id": item_id, "task": task, "status": "failed", "error": "scorer returned no total_score"}
    return {
        "item_id": item_id,
        "task": task,
        "status": "succeeded",
        "total_score": float(total),
        "score_dict": score_dict,
        "length": meta["length"],
        "ins_id": meta["ins_id"],
        "param_id": meta["param_id"],
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cv(values: list[float]) -> float | None:
    """Coefficient of variation (population std / mean); paper IFS, Eq. 6."""
    if len(values) < 2:
        return None
    mu = statistics.mean(values)
    if mu == 0:
        return None
    return statistics.pstdev(values) / mu


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Port of Evaluator.get_total_score_df + paper IFS (secondary)."""
    # D1: include scored_zero failures so each task's ARS mean denominator
    # counts them as 0 (constant denominator = full selected set per task).
    valid = [r for r in results if r["status"] in ("succeeded", "scored_zero")]
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in valid:
        by_task.setdefault(r["task"], []).append(r)

    ars_t: dict[str, float] = {}
    for task in TASK_ORDER:
        rows = by_task.get(task)
        if not rows:
            continue
        ars_t[task] = _mean([r["total_score"] for r in rows])

    # Task-weighted macro (wavg) + unweighted avg over the tasks actually present.
    from math import isfinite  # noqa: F401  (kept explicit for clarity)
    present_tasks = [t for t in TASK_ORDER if t in ars_t]
    weights: dict[str, float] = {}
    if present_tasks:
        # w_t = task_total_pts / sum(task_total_pts) over present tasks.
        # ARS_Scores.get_total_scores_weights derives this from score_map.
        pts = {t: SCORE_MAP[t]["total_score"] for t in present_tasks}
        denom = sum(pts.values())
        weights = {t: pts[t] / denom for t in present_tasks}
    wavg = sum(weights[t] * ars_t[t] for t in present_tasks) if present_tasks else None
    avg = _mean([ars_t[t] for t in present_tasks]) if present_tasks else None

    # By-length: mean total_score grouped by (task, length), then mean across tasks.
    lengths = sorted({r["length"] for r in valid})
    by_length: dict[str, float | None] = {}
    for length in lengths:
        per_task_means = []
        for task in present_tasks:
            rows = [r for r in by_task.get(task, []) if r["length"] == length]
            if rows:
                per_task_means.append(_mean([r["total_score"] for r in rows]))
        by_length[str(length)] = _mean(per_task_means) if per_task_means else None

    # IFS (secondary, our computation from paper Eq. 6): within each task, group by
    # the dimension, take per-group mean ARS, CV across group means; average over
    # tasks. dims: Expression=ins_id, Variable=param_id, Length=length.
    def ifs_dim(dim: str) -> float | None:
        cvs = []
        for task in present_tasks:
            rows = by_task.get(task, [])
            groups: dict[Any, list[float]] = {}
            for r in rows:
                groups.setdefault(r[dim], []).append(r["total_score"])
            group_means = [_mean(v) for v in groups.values() if v]
            cv = _cv(group_means)
            if cv is not None:
                cvs.append(cv)
        return _mean(cvs) if cvs else None

    ifs = {
        "expression": ifs_dim("ins_id"),
        "variable": ifs_dim("param_id"),
        "length": ifs_dim("length"),
    }
    ifs_present = [v for v in ifs.values() if v is not None]
    ifs["avg"] = _mean(ifs_present) if ifs_present else None

    return {
        "ars_overall": wavg,          # headline (task-weighted macro)
        "ars_overall_unweighted": avg,
        "ars_by_task": ars_t,
        "task_weights": weights,
        "ars_by_length": by_length,
        "ifs_secondary": ifs,
        "metric_name": "ARS_overall",
    }


def sum_rollout_usage(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the tested-API (candidate rollout) token usage from raw_response."""
    prompt = completion = total = reported = 0
    for row in rollouts:
        raw = row.get("raw_response")
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if isinstance(usage, dict):
            prompt += int(usage.get("prompt_tokens") or 0)
            completion += int(usage.get("completion_tokens") or 0)
            total += int(usage.get("total_tokens") or 0)
            reported += 1
    return {
        "requests_with_usage": reported,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


# Populated at load time from the vendored ARS_Scores.ScoreTools().score_map so
# aggregate() can read per-task total points without re-loading the module.
SCORE_MAP: dict[str, dict[str, float]] = {}


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    rollout_path = Path(args.rollouts).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != "LIFBench" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("official LIFBench scorer requires enabled dataset_id='LIFBench'")

    vendor_dir = (
        Path(args.vendor_dir).expanduser().resolve() if args.vendor_dir
        else input_path.parent / SCORING_VENDOR_DIRNAME
    )
    func_map, score_tools, vendor_origins = load_scoring(vendor_dir)
    global SCORE_MAP
    SCORE_MAP = score_tools.score_map

    sources = read_jsonl(input_path, config["fields"]["id"])
    if args.limit is not None:
        sources = sources[: args.limit]
    rollouts = read_jsonl(rollout_path, "item_id")
    rollout_by_id = {str(row["item_id"]): row for row in rollouts}
    missing = [str(row["id"]) for row in sources if str(row["id"]) not in rollout_by_id]
    if missing:
        raise ValueError(f"rollout artifact is missing {len(missing)} selected items")

    # Candidate model/endpoint from the rollout's run_manifest.json (the scorer's
    # own config carries no rollout override, so api_base would be null).
    rollout_manifest_path = rollout_path.parent / "run_manifest.json"
    rollout_meta = (
        json.loads(rollout_manifest_path.read_text()).get("rollout", {})
        if rollout_manifest_path.exists() else {}
    )
    rollout_model = rollout_meta.get("model")
    rollout_endpoint = rollout_meta.get("api_base")

    manifest = {
        "schema_version": "1.0", "created_at": se.utc_now(),
        "status": "planned" if args.dry_run else "running",
        "run_type": "lifbench_rule_based_scoring", "dataset_id": dataset_id,
        "input": {"path": str(input_path), "sha256": se.sha256_file(input_path), "selected_count": len(sources)},
        "source_rollouts": {"path": str(rollout_path), "sha256": se.sha256_file(rollout_path)},
        "candidate_model": rollout_model,
        "judge": None,  # LIFBench is 100% rule-based; there is NO LLM judge.
        "metric": {
            "name": "LIFBench ARS", "implementation": "official rule-based rubric (EvaluateFunc + ARS_Scores)",
            "upstream_commit": PINNED_COMMIT,
            "scoring_source_origin": vendor_origins,
            "scoring_source_sha256": SCORING_VENDOR_SHA256,
            "aggregation": "per-task mean total_score -> task-weighted macro (wavg); IFS secondary (paper Eq.6)",
        },
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if output_dir is None:
        output_dir = se.default_output_dir(dataset_id, rollout_model or "lifbench")
    output_dir.mkdir(parents=True, exist_ok=False)
    se.write_json(output_dir / "run_manifest.json", manifest)

    _t_total0 = time.monotonic()
    _progress = se.ProgressLog(
        Path(args.progress_file).expanduser() if args.progress_file else output_dir / "progress.log",
        args.progress_total if args.progress_total else len(sources),
        dataset_id, rollout_meta.get("model"), rollout_meta.get("api_base"),
        # No LLM judge: label the "judge" columns as the local rule-based scorer.
        "rule-based (LIFEval/ARS)", "local",
    )
    _run_label = args.run_label

    # Scoring is pure-CPU and deterministic; a simple in-order loop keeps the
    # progress.log readable and reproducible (no threads needed).
    _t_score0 = time.monotonic()
    results: list[dict[str, Any]] = []
    for source in sources:
        item_id = str(source["id"])
        _t0 = time.monotonic()
        result = score_one(source, rollout_by_id[item_id], func_map)
        results.append(result)
        with (output_dir / "judgments.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        _progress.item_done(
            "judge", result.get("item_id"), result.get("status") == "succeeded",
            round(time.monotonic() - _t0, 3), _run_label,
        )
    score_seconds = round(time.monotonic() - _t_score0, 3)

    valid = [r for r in results if r["status"] == "succeeded"]
    failed = [r for r in results if r["status"] != "succeeded"]
    coverage = len(valid) / len(sources) if sources else None
    complete = len(valid) == len(sources) and len(sources) > 0
    # D1: turn each failed item into a 0-score record for its task so the
    # ARS means below have a constant denominator (= full selected set).
    for _f in failed:
        _src = next((s for s in sources if str(s["id"]) == _f["item_id"]), None)
        _meta = _src.get("metadata", {}) if _src else {}
        _f2 = dict(_f)
        _f2.update({"status": "scored_zero", "total_score": 0.0,
                    "task": _f.get("task") or _meta.get("task"),
                    "length": _meta.get("length"), "ins_id": _meta.get("ins_id"),
                    "param_id": _meta.get("param_id")})
        results[results.index(_f)] = _f2
    if complete:
        status = "succeeded"
        note = None
    elif valid:
        status = "partial"
        note = f"非完整对榜分：{len(failed)}/{len(sources)} 条失败，分数基于 {len(valid)} 条成功样本"
    else:
        status = "failed"
        note = "全部失败"

    _has_scored = any(r["status"] in ("succeeded", "scored_zero") for r in results)
    agg = aggregate(results) if _has_scored else {"metric_name": "ARS_overall"}
    total_seconds = round(time.monotonic() - _t_total0, 3)
    record = {
        "schema_version": "1.0",
        "status": status,
        "dataset_id": dataset_id,
        "selected_items": len(sources),
        "successful_items": len(valid),
        "failed_items": len(failed),
        "failed_count": len(failed),
        "truncated_count": sum(1 for row in rollouts if row.get("truncated")),
        # fail_detail: rollout-vs-judge split + reason tally from result rows
        "rollout_failures": sum(
            1 for _r in results
            if _r.get("status") != "succeeded"
            and _r.get("error") == "source rollout failed"
        ),
        "judge_failures": sum(
            1 for _r in results
            if _r.get("status") != "succeeded"
            and _r.get("error") != "source rollout failed"
        ),
        "failure_reasons": se._tally_failure_reasons(results),
        "failed_item_ids": [r["item_id"] for r in failed],
        "note": note,
        "coverage": coverage,
        "timing": {
            "rollout_seconds": None,      # scorer consumes existing rollouts
            "judge_seconds": score_seconds,  # rule-based scoring wall-clock
            "total_seconds": total_seconds,
        },
        "usage": {
            "tested_api": {
                "role": "candidate_rollout",
                "model": rollout_model,
                "endpoint": rollout_endpoint,
                "requests": len(rollouts),
                **sum_rollout_usage(rollouts),
            },
            # No LLM judge in LIFBench: scoring is 100% local rule-based.
            "judge": None,
        },
        **agg,
    }
    manifest["status"] = record["status"]
    manifest["result"] = record
    se.write_json(output_dir / "eval_record.json", record)
    se.write_json(output_dir / "run_manifest.json", manifest)
    if _run_label is None:
        _progress.footer(record)
    print(json.dumps(record, ensure_ascii=False))
    return 0 if complete else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

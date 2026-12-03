#!/usr/bin/env python3
"""Roll out a candidate model on LIFBench with the official per-task decode budget.

LIFBench's official ``evaluation/Inference.py`` uses a **per-task**
``max_generate_tokens`` (list-* except multi_query_id -> 100; find_dup_text /
batch_label -> 4096; else 512). The generic ``self_eval.py`` rollout applies a
single ``max_tokens`` to every item, so LIFBench needs this dedicated
orchestrator: it reads ``metadata.max_generate_tokens`` from each prepared row
and overrides the per-item rollout ``max_tokens`` accordingly, then hands the
produced ``rollouts.jsonl`` to ``lifbench_eval.py`` (the 100%%-rule-based scorer
— NO LLM judge) for scoring.

Decode temperature: the official inference is **greedy (temperature = 0.0)**,
and only ``--temperature 0.0`` produces numbers comparable to the official
leaderboard. ``DEFAULT_TEMPERATURE`` below is a *knob* (see the constant's
comment); pass ``--temperature 0.0`` for an on-leaderboard run.

Failed-sample redo (mirrors ``summhay_run.py``): after the initial rollout +
score, if the run is not fully covered, this orchestrator automatically re-rolls
**only the failed items** (reusing every good rollout byte-for-byte) up to
``MAX_REDO_ROUNDS`` rounds, merging and re-scoring each round. ``--resume-from
<dir>`` seeds that redo loop from an already-finished (possibly partial) run's
``rollouts.jsonl`` + ``scoring/judgments.jsonl`` so a partial run can be
completed without re-rolling the samples that already succeeded.

Design mirrors ``summhay_run.py``: reuse ``self_eval.run_rollout`` verbatim in a
thread pool, write ``run_manifest.json`` carrying the ``rollout`` block (model +
public endpoint) so the scorer can attribute usage/endpoint, drive one shared
``progress.log``, then subprocess-invoke the scorer passing
``--progress-file / --progress-total / --run-label``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402

# Decode temperature default (our knob, NOT the official value). The official
# LIFBench inference is greedy (temperature = 0.0); only temperature 0.0 is
# comparable to the published leaderboard. This default is set to 1.0 per an
# explicit user request; pass --temperature 0.0 for an on-leaderboard run.
DEFAULT_TEMPERATURE = 1.0
MAX_REDO_ROUNDS = 0  # default: auto-redo disabled (--max-redo-rounds N to re-enable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="LIFBench dataset config JSON")
    parser.add_argument("--rollout-config", help="Rollout config JSON (defaults to <config-dir>/rollout.json)")
    parser.add_argument("--secrets-config", help="Secrets JSON (defaults to configs/secrets.json)")
    parser.add_argument("--output-dir", help="New output directory; defaults to the §4.6 fallback path")
    parser.add_argument("--limit", type=int, help="Roll out only the first N rows (smoke test)")
    parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE,
        help=f"Decode temperature (official greedy=0.0 for leaderboard alignment; default {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--resume-from",
        help="Complete a prior (possibly partial) run: reuse its rollouts.jsonl + "
             "scoring/judgments.jsonl and re-roll ONLY the failed items.",
    )
    parser.add_argument(
        "--max-redo-rounds", type=int, default=MAX_REDO_ROUNDS,
        help=f"Cap on automatic failed-sample redo rounds (default {MAX_REDO_ROUNDS}; 0 disables redo)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None,
        help="OFF-LEADERBOARD capability-probe override: force this uniform decode "
             "max_tokens on EVERY task, overriding the official per-task budget "
             "(metadata.max_generate_tokens = 100/512/4096). Default None keeps the "
             "official budget (leaderboard-comparable). Applies to fresh + redo rollouts.",
    )
    parser.add_argument("--skip-model-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_jsonl_simple(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compute_failed_ids(
    selected: list[dict[str, Any]],
    rollouts_by_id: dict[str, dict[str, Any]],
    judgments_by_id: dict[str, dict[str, Any]],
) -> list[str]:
    """Item ids whose rollout failed OR whose rule-based judgment failed/absent."""
    failed: list[str] = []
    for row in selected:
        iid = row["item_id"]
        if rollouts_by_id.get(iid, {}).get("status") != "succeeded":
            failed.append(iid)
            continue
        if judgments_by_id and judgments_by_id.get(iid, {}).get("status") != "succeeded":
            failed.append(iid)
    return failed


def do_rollout(
    rows: list[dict[str, Any]],
    settings: dict[str, Any],
    secret: str | None,
    all_secrets: list[str],
    output_dir: Path,
    progress: se.ProgressLog,
    concurrency: int,
    run_label: str | None = None,
    max_tokens_override: int | None = None,
) -> list[dict[str, Any]]:
    """Roll out every row, overriding max_tokens per-item from metadata.

    If ``max_tokens_override`` is a positive int, it forces that uniform decode
    ceiling on EVERY row, winning over the official per-task
    ``metadata.max_generate_tokens`` budget (OFF-leaderboard capability probe).
    When None (default) the official per-task budget path runs unchanged.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rollout_path = output_dir / "rollouts.jsonl"

    def run_one(row: dict[str, Any]) -> dict[str, Any]:
        per_item = deepcopy(settings)
        if isinstance(max_tokens_override, int) and max_tokens_override > 0:
            # OFF-leaderboard capability probe: uniform ceiling on every task,
            # overriding the official per-task budget below.
            per_item["max_tokens"] = max_tokens_override
        else:
            budget = row.get("metadata", {}).get("max_generate_tokens")
            if isinstance(budget, int) and budget > 0:
                # THE LIFBench-specific override: official per-task decode budget.
                per_item["max_tokens"] = budget
        t0 = time.monotonic()
        result = se.run_rollout(row, per_item, secret, all_secrets)
        progress.item_done(
            "rollout", result.get("item_id"),
            result.get("status") == "succeeded",
            round(time.monotonic() - t0, 3), run_label,
        )
        return result

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for result in pool.map(run_one, rows):
            results.append(result)
    se.write_jsonl(rollout_path, results)
    return results


def score_subprocess(
    config_path: Path,
    dataset_config_path: Path,
    rollouts_path: Path,
    score_dir: Path,
    progress_file: Path | None,
    progress_total: int,
    run_label: str,
    limit: int | None,
) -> dict[str, Any]:
    """Invoke the rule-based scorer and return its eval_record (dict)."""
    cmd = [
        sys.executable, str(SCRIPT_DIR / "lifbench_eval.py"),
        "--config", str(config_path),
        "--dataset-config", str(dataset_config_path),
        "--rollouts", str(rollouts_path),
        "--output-dir", str(score_dir),
        "--progress-total", str(progress_total),
        "--run-label", run_label,
    ]
    if progress_file is not None:
        cmd += ["--progress-file", str(progress_file)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode == 2:
        raise RuntimeError(f"lifbench_eval.py failed: {proc.stderr.strip()}")
    rec_path = score_dir / "eval_record.json"
    return json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}


def run_redo_rounds(
    parent_dir: Path,
    base_rollouts: dict[str, dict[str, Any]],
    base_judgments: dict[str, dict[str, Any]],
    selected: list[dict[str, Any]],
    rollout_settings: dict[str, Any],
    secret: str | None,
    all_secrets: list[str],
    config_path: Path,
    dataset_config_path: Path,
    max_rounds: int, max_tokens_override: int | None = None,) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[float], int, Path | None]:
    """Re-roll only the failed items up to max_rounds, merging & re-scoring.

    Returns (final_record, merged_rollouts, extra_rollout_seconds, rounds_run,
    final_score_dir). rounds_run == 0 means there was nothing to redo."""
    order = {row["item_id"]: i for i, row in enumerate(selected)}
    cur_rollouts = dict(base_rollouts)
    cur_judg = dict(base_judgments)
    extra: list[float] = []
    rounds = 0
    record: dict[str, Any] | None = None
    final_score_dir: Path | None = None
    merged: list[dict[str, Any]] = sorted(
        cur_rollouts.values(), key=lambda r: order.get(r["item_id"], 1 << 30)
    )

    for rnd in range(1, max_rounds + 1):
        failed = compute_failed_ids(selected, cur_rollouts, cur_judg)
        if not failed:
            break
        redo_dir = parent_dir / f"redo{rnd}"
        redo_rows = [selected[order[i]] for i in failed]
        prog = se.ProgressLog(
            redo_dir / "progress.log", len(failed), "LIFBench",
            rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
            "rule-based (LIFEval/ARS)", "local",
            total_note=f"(LIFBench redo 第 {rnd} 轮：补 {len(failed)} 条失败样本)",
        )
        t0 = time.monotonic()
        fresh = do_rollout(
            redo_rows, rollout_settings, secret, all_secrets, redo_dir / "rollout", prog,
            rollout_settings.get("max_workers", 8), run_label=f"redo{rnd}",
            max_tokens_override=max_tokens_override,
        )
        extra.append(round(time.monotonic() - t0, 3))
        for r in fresh:
            cur_rollouts[r["item_id"]] = r
        merged = sorted(cur_rollouts.values(), key=lambda r: order.get(r["item_id"], 1 << 30))
        merged_path = redo_dir / "rollouts.jsonl"
        se.write_jsonl(merged_path, merged)
        # The scorer reads model/endpoint from <rollouts.jsonl>.parent/run_manifest.json
        # (lifbench_eval.py); write one next to the merged file so redo-round
        # records carry usage.tested_api model+endpoint (not null).
        se.write_json(redo_dir / "run_manifest.json", {
            "schema_version": "1.0", "created_at": se.utc_now(),
            "run_type": "lifbench_redo", "dataset_id": "LIFBench",
            "rollout": {**se.public_endpoint(rollout_settings),
                        "model": rollout_settings.get("model")},
        })
        score_dir = redo_dir / "scoring"
        # Give the redo scorer its own progress.log (score_dir/progress.log) so
        # the round's rollout progress (total=failed) and judge progress
        # (total=selected) stay in separate, self-consistent files.
        record = score_subprocess(
            config_path, dataset_config_path, merged_path, score_dir,
            None, len(selected), f"redo{rnd}", None,
        )
        judg_path = score_dir / "judgments.jsonl"
        cur_judg = {j["item_id"]: j for j in read_jsonl_simple(judg_path)} if judg_path.is_file() else {}
        final_score_dir = score_dir
        rounds = rnd
        if record.get("status") == "succeeded":
            break

    return record, merged, extra, rounds, final_score_dir


def print_summary(record: dict[str, Any], output_dir: Path) -> None:
    """Print a human-readable final-metrics table to stdout (§ final print)."""
    line = "=" * 68
    print("\n" + line)
    print(f"LIFBench 最终指标  —  status = {record.get('status')}")
    print(line)
    cov = record.get("coverage")
    print(f"coverage        : {cov if cov is None else round(cov, 4)}  "
          f"({record.get('successful_items')}/{record.get('selected_items')})")
    if record.get("failed_count"):
        print(f"failed          : {record.get('failed_count')}  {record.get('note') or ''}")
    ao = record.get("ars_overall")
    au = record.get("ars_overall_unweighted")
    print(f"ARS_overall     : {ao if ao is None else round(ao, 4)}   (headline, task-weighted macro)")
    print(f"ARS unweighted  : {au if au is None else round(au, 4)}")
    by_task = record.get("ars_by_task") or {}
    if by_task:
        print("\n--- ARS by task ---")
        for task, val in by_task.items():
            print(f"  {task:32} {round(val, 4)}")
    ifs = record.get("ifs_secondary") or {}
    if ifs:
        print("\n--- IFS (secondary, lower=better) ---")
        for key, val in ifs.items():
            print(f"  {key:12} {round(val, 4) if val is not None else None}")
    timing = record.get("timing") or {}
    if timing:
        print("\n--- timing (s) ---")
        print(f"  rollout={timing.get('rollout_seconds')}  "
              f"judge={timing.get('judge_seconds')}  total={timing.get('total_seconds')}")
    usage = (record.get("usage") or {}).get("tested_api") or {}
    if usage:
        print("\n--- usage (candidate) ---")
        print(f"  model={usage.get('model')}  requests={usage.get('requests')}  "
              f"total_tokens={usage.get('total_tokens')}")
    print(f"\noutput_dir      : {output_dir}")
    print(line)


def setup(args: argparse.Namespace):
    """Resolve config / rollout settings / secrets / selected rows (shared)."""
    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != "LIFBench" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("LIFBench orchestrator requires enabled dataset_id='LIFBench'")

    rollout_config_path = (
        Path(args.rollout_config).expanduser().resolve()
        if args.rollout_config else config_path.parent / "rollout.json"
    )
    if args.rollout_config and not rollout_config_path.is_file():
        raise ValueError(f"rollout config is not a file: {rollout_config_path}")
    if rollout_config_path.is_file():
        config, _ = se.load_rollout_config(rollout_config_path, config)
    if config.get("rollout") is None:
        raise ValueError("rollout settings are required (rollout.json or --rollout-config)")
    rollout_settings = config["rollout"]
    rollout_settings["temperature"] = args.temperature

    if not input_path.is_file():
        raise ValueError(f"input is not a file: {input_path}")
    rows = se.load_rows(input_path, config["fields"], metadata_fields=config["metadata_fields"],
                        metadata_optional_fields=config["metadata_optional_fields"])
    selected = se.select_rows(rows, config["sampling"]["max_samples"], config["sampling"]["seed"])
    if args.limit is not None:
        selected = selected[: args.limit]
    return config_path, dataset_config_path, config, dataset_id, input_path, rollout_settings, selected


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_redo_rounds < 0:
        raise ValueError("--max-redo-rounds must be >= 0")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None

    (config_path, dataset_config_path, config, dataset_id, input_path,
     rollout_settings, selected) = setup(args)

    if args.dry_run:
        plan = {
            "status": "planned", "dataset_id": dataset_id, "selected_count": len(selected),
            "mode": "resume" if args.resume_from else "fresh",
            "rollout": {
                "host": se.endpoint_host(rollout_settings["api_base"]),
                "model": rollout_settings["model"],
                "temperature": rollout_settings.get("temperature"),
                "max_tokens": "per-task (metadata.max_generate_tokens)",
            },
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    secrets_path = (
        Path(args.secrets_config).expanduser().resolve() if args.secrets_config
        else SCRIPT_DIR.parent / "configs" / "secrets.json"
    )
    keys = se.load_secrets_config(secrets_path)
    rollout_secret = se.get_secret(rollout_settings, keys)
    all_secrets = [v for v in (rollout_secret,) if v]
    if not args.skip_model_check:
        se.validate_model(rollout_settings, rollout_secret, all_secrets)

    if output_dir is None:
        output_dir = se.default_output_dir(dataset_id, rollout_settings["model"])
    output_dir.mkdir(parents=True, exist_ok=False)

    t_total0 = time.monotonic()

    manifest = {
        "schema_version": "1.0", "created_at": se.utc_now(),
        "status": "running",
        "run_type": "lifbench_resume" if args.resume_from else "lifbench_rollout",
        "dataset_id": dataset_id,
        "input": {"path": str(input_path), "selected_count": len(selected)},
        "rollout": {**se.public_endpoint(rollout_settings), "model": rollout_settings["model"],
                    "temperature": args.temperature,
                    "max_tokens": "per-task (metadata.max_generate_tokens)"},
    }
    if args.resume_from:
        manifest["resume_from"] = str(Path(args.resume_from).expanduser().resolve())
    se.write_json(output_dir / "run_manifest.json", manifest)

    order = {row["item_id"]: i for i, row in enumerate(selected)}
    main_progress: se.ProgressLog | None = None

    if args.resume_from:
        # ---- RESUME: seed the redo loop from a prior run, re-roll only failures.
        src = Path(args.resume_from).expanduser().resolve()
        src_rollouts_path = src / "rollouts.jsonl"
        if not src_rollouts_path.is_file():
            raise ValueError(f"--resume-from has no rollouts.jsonl: {src_rollouts_path}")
        base_rollouts = {r["item_id"]: r for r in read_jsonl_simple(src_rollouts_path)}
        missing = [row["item_id"] for row in selected if row["item_id"] not in base_rollouts]
        if missing:
            raise ValueError(f"--resume-from is missing {len(missing)} selected items; not a full prior run")
        src_judg_path = src / "scoring" / "judgments.jsonl"
        base_judg = ({j["item_id"]: j for j in read_jsonl_simple(src_judg_path)}
                     if src_judg_path.is_file() else {})
        failed_before = compute_failed_ids(selected, base_rollouts, base_judg)
        print(json.dumps({"resume_from": str(src), "failed_to_redo": len(failed_before)}, ensure_ascii=False))
        rollout_seconds = 0.0
    else:
        # ---- FRESH: full rollout of every selected item, then score.
        progress = se.ProgressLog(
            output_dir / "progress.log", len(selected), dataset_id,
            rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
            "rule-based (LIFEval/ARS)", "local",
        )
        main_progress = progress
        t_roll0 = time.monotonic()
        rollouts = do_rollout(
            selected, rollout_settings, rollout_secret, all_secrets, output_dir, progress,
            rollout_settings.get("max_workers", 8), run_label="run1",
            max_tokens_override=args.max_tokens,
        )
        rollout_seconds = round(time.monotonic() - t_roll0, 3)
        manifest["status"] = "rolled_out"
        manifest["rollout"]["succeeded"] = sum(1 for r in rollouts if r.get("status") == "succeeded")
        manifest["rollout"]["selected"] = len(rollouts)
        manifest["rollout"]["rollout_seconds"] = rollout_seconds
        se.write_json(output_dir / "run_manifest.json", manifest)

        record = score_subprocess(
            config_path, dataset_config_path, output_dir / "rollouts.jsonl",
            output_dir / "scoring", output_dir / "progress.log", len(selected), "run1", args.limit,
        )
        base_rollouts = {r["item_id"]: r for r in rollouts}
        judg_path = output_dir / "scoring" / "judgments.jsonl"
        base_judg = ({j["item_id"]: j for j in read_jsonl_simple(judg_path)}
                     if judg_path.is_file() else {})

    # ---- Shared: automatic failed-sample redo (both fresh & resume feed this).
    redo_record, merged, extra_seconds, rounds_run, redo_score_dir = run_redo_rounds(
        output_dir, base_rollouts, base_judg, selected, rollout_settings,
        rollout_secret, all_secrets, config_path, dataset_config_path, args.max_redo_rounds,
        max_tokens_override=args.max_tokens,
    )

    if args.resume_from and rounds_run == 0:
        # Nothing failed in the resumed run: score the reused rollouts as-is.
        se.write_jsonl(output_dir / "rollouts.jsonl", merged)
        record = score_subprocess(
            config_path, dataset_config_path, output_dir / "rollouts.jsonl",
            output_dir / "scoring", output_dir / "progress.log", len(selected), "run1", None,
        )
    elif rounds_run > 0:
        record = redo_record or {}
        # Materialize the final merged (post-redo) artifacts at the top level.
        se.write_jsonl(output_dir / "rollouts_completed.jsonl", merged)
        if redo_score_dir is not None:
            final_judg = redo_score_dir / "judgments.jsonl"
            if final_judg.is_file():
                se.write_jsonl(output_dir / "judgments_completed.jsonl", read_jsonl_simple(final_judg))
    # else fresh run already complete -> record from the initial score stands.

    total_seconds = round(time.monotonic() - t_total0, 3)
    timing = record.get("timing", {}) or {}
    record["timing"] = {
        "rollout_seconds": round(rollout_seconds + sum(extra_seconds), 3),
        "judge_seconds": timing.get("judge_seconds"),
        "total_seconds": total_seconds,
    }
    record["redo_rounds_run"] = rounds_run
    se.write_json(output_dir / "eval_record.json", record)

    manifest["status"] = record.get("status")
    manifest["redo_rounds_run"] = rounds_run
    se.write_json(output_dir / "run_manifest.json", manifest)

    if main_progress is not None:
        main_progress.footer(record)

    print_summary(record, output_dir)
    print(json.dumps({"status": record.get("status"), "output_dir": str(output_dir),
                      "ars_overall": record.get("ars_overall"),
                      "redo_rounds_run": rounds_run}, ensure_ascii=False))
    return 0 if record.get("status") == "succeeded" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

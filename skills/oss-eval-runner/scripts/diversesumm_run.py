#!/usr/bin/env python3
"""Run the full DiverseSumm evaluation (candidate rollout + official scorer).

DiverseSumm's reported metric (paper Table 6 ``size_coverage``) is the mean
Coverage-Likert rating over all 245 stories from a single evaluation pass, so
this orchestrator defaults to ONE run (``--runs 1``); pass ``--runs N`` to
average N independent full cycles when a variance estimate is wanted (the
candidate decode setting temperature=1.0 makes each rollout non-deterministic).

Why a dedicated runner and not ``self_eval.py`` directly: DiverseSumm cannot be
scored by the generic single-call judge — the official Coverage-Likert prompt
serializes the whole per-story question-answer set into one grading call built
verbatim from the checksummed prompt-figure text (see ``diversesumm_eval.py``) —
so the generic CLI is guarded to reject dataset_id=='DiverseSumm'. This runner
is the supported entry point; it reuses ``self_eval``'s rollout implementation
as a library (never re-implementing request/retry/redaction/usage capture) and
delegates scoring to ``diversesumm_eval.py`` verbatim.

Each run writes its own ``run_<k>/`` directory (rollouts.jsonl,
run_manifest.json) plus a ``run_<k>/score/`` directory (judgments.jsonl,
eval_record.json); the top-level ``eval_record.json`` carries the averaged
scores, per-run scores, and summed API/judge token usage. With --runs 1 the
top-level record simply forwards the single run's numbers.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402

# Dataset-level metrics we average across runs. faithfulness_rating_mean is only
# present when --faithfulness was passed; aggregate() tolerates its absence.
POOLED_KEYS = [
    "coverage_rating_mean",
    "faithfulness_rating_mean",
]


MAX_REDO_ROUNDS = 0  # default: auto-redo disabled (set >0 to re-enable failed-sample redo)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def auto_redo_run(
    args: argparse.Namespace,
    selected: list[dict[str, Any]],
    rollout_settings: dict[str, Any],
    rollout_secret: str | None,
    all_secrets: list[str],
    run_dir: Path,
    rollout_path: Path,
    record: dict[str, Any],
    dataset_id: str,
    judge_host: str,
    judge_model: str,
) -> tuple[dict[str, Any], list[float], int]:
    """Redo only the failed stories of one run, up to MAX_REDO_ROUNDS.

    Failure set = stories whose candidate rollout failed OR whose
    Coverage-Likert judgment failed (read from run_dir/score/judgments.jsonl;
    the 3 observed failures are judge-side truncation, finish_reason=length).
    Each round re-rolls just those stories into a run_dir-redo<N>/ sibling at
    the candidate's temperature=1.0 (yielding a fresh, often shorter summary
    the judge can rate), merges with the still-good rollouts by item_id, and
    re-scores. Returns (final_record, extra_rollout_seconds, rounds_run);
    rounds_run == 0 leaves the input record untouched (nothing to redo or the
    scorer produced no per-story judgments).
    """
    order = {row["item_id"]: i for i, row in enumerate(selected)}
    base_name = re.sub(r"-redo\d+$", "", run_dir.name)
    current_rollouts = {r["item_id"]: r for r in _read_jsonl(rollout_path)}
    current_score_dir = run_dir / "score"
    extra_seconds: list[float] = []
    rounds_run = 0

    for round_index in range(1, MAX_REDO_ROUNDS + 1):
        judgments_path = current_score_dir / "judgments.jsonl"
        if not judgments_path.is_file():
            break  # scorer produced no per-story judgments; nothing to target
        judged = {j["item_id"]: j for j in _read_jsonl(judgments_path)}
        failed_ids = [
            row["item_id"] for row in selected
            if judged.get(row["item_id"], {}).get("status") != "succeeded"
            or current_rollouts.get(row["item_id"], {}).get("status") != "succeeded"
        ]
        if not failed_ids:
            break

        redo_dir = run_dir.parent / f"{base_name}-redo{round_index}"
        redo_rows = [selected[order[i]] for i in failed_ids]
        _progress = se.ProgressLog(
            redo_dir / "progress.log", len(failed_ids), dataset_id,
            rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
            judge_model, judge_host,
            total_note=f"(DiverseSumm redo \u7b2c {round_index} \u8f6e\uff1a\u8865 {len(failed_ids)} \u6761\u5931\u8d25\u6837\u672c)",
        )
        # Re-roll only the failed stories into the redo dir.
        redo_rollout_path, r_seconds = do_rollout(
            redo_rows, rollout_settings, rollout_secret, all_secrets,
            redo_dir / "rollout", rollout_settings["model"], _progress,
            f"redo{round_index}",
        )
        extra_seconds.append(r_seconds)
        # Merge fresh rollouts over the still-good ones, preserving input order.
        for r in _read_jsonl(redo_rollout_path):
            current_rollouts[r["item_id"]] = r
        merged = sorted(current_rollouts.values(),
                        key=lambda r: order.get(r["item_id"], 1 << 30))
        merged_path = redo_dir / "rollouts_merged.jsonl"
        se.write_jsonl(merged_path, merged)
        # Re-score the merged set into redo_dir/score.
        score_dir = redo_dir / "score"
        record = score_run(args, merged_path, score_dir)
        rounds_run = round_index
        current_rollouts = {r["item_id"]: r for r in merged}
        current_score_dir = score_dir
        if record.get("status") == "succeeded":
            break

    return record, extra_seconds, rounds_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="DiverseSumm dataset config JSON")
    parser.add_argument("--rollout-config", help="Rollout config JSON (candidate model/endpoint)")
    parser.add_argument("--output-dir", help="New output directory (must not exist); defaults to ./self-eval_results/eval_report/<dataset>/<model>-<date>-v<N>")
    parser.add_argument("--secrets-config", help="Named API-key JSON")
    parser.add_argument("--runs", type=int, default=1, help="Number of full cycles to average (default 1; paper reports a single pass)")
    parser.add_argument(
        "--faithfulness", action="store_true",
        help="Also run the per-article Faithfulness-Likert metric (10x judge calls per story)",
    )
    parser.add_argument("--limit", type=int, help="Evaluate only the first N selected rows")
    parser.add_argument("--max-workers", type=int, help="Concurrent stories in the judge stage (defaults to the scorer's own default)")
    parser.add_argument("--skip-model-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def do_rollout(
    selected: list[dict[str, Any]],
    rollout_settings: dict[str, Any],
    secret: str | None,
    all_secrets: list[str],
    run_dir: Path,
    rollout_model: str,
    progress: "se.ProgressLog | None" = None,
    run_label: str | None = None,
) -> tuple[Path, float]:
    """Produce rollouts.jsonl + run_manifest.json for one run.

    Reuses ``self_eval.run_rollout`` verbatim (which preserves each response's
    OpenAI ``usage`` in raw_response), run concurrently with the configured
    rollout max_workers. Writes the minimal run_manifest.json whose ``rollout``
    block diversesumm_eval.py reads for candidate model/endpoint. Returns the
    rollouts path plus the wall-clock seconds spent producing the summaries.
    """
    max_workers = max(1, int(rollout_settings.get("max_workers", 4)))
    rollouts: list[dict[str, Any]] = []
    _t_rollout0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(se.run_rollout, row, rollout_settings, secret, all_secrets)
            for row in selected
        ]
        for future in as_completed(futures):
            _r = future.result()
            rollouts.append(_r)
            if progress is not None:
                progress.item_done(
                    "rollout", _r.get("item_id"), _r.get("status") == "succeeded",
                    None, run_label,
                )
    rollout_seconds = round(time.monotonic() - _t_rollout0, 3)
    # Preserve input order for determinism of the artifact.
    order = {row["item_id"]: i for i, row in enumerate(selected)}
    rollouts.sort(key=lambda r: order.get(r["item_id"], 1 << 30))
    run_dir.mkdir(parents=True, exist_ok=False)
    rollout_path = run_dir / "rollouts.jsonl"
    se.write_jsonl(rollout_path, rollouts)
    se.write_json(run_dir / "run_manifest.json", {
        "schema_version": "1.0",
        "created_at": se.utc_now(),
        "run_type": "diversesumm_candidate_rollout",
        "rollout": {**se.public_endpoint(rollout_settings), "model": rollout_model},
        "rollout_seconds": rollout_seconds,
    })
    return rollout_path, rollout_seconds


def score_run(args: argparse.Namespace, rollout_path: Path, score_dir: Path,
              progress_file: Path | None = None, progress_total: int | None = None,
              run_label: str | None = None) -> dict[str, Any]:
    """Invoke diversesumm_eval.py on one run's rollouts; return its eval_record."""
    cmd = [
        sys.executable, str(SCRIPT_DIR / "diversesumm_eval.py"),
        "--config", args.config,
        "--dataset-config", args.dataset_config,
        "--rollouts", str(rollout_path),
        "--output-dir", str(score_dir),
    ]
    if args.faithfulness:
        cmd += ["--faithfulness"]
    if args.max_workers is not None:
        cmd += ["--max-workers", str(args.max_workers)]
    if progress_file is not None:
        cmd += ["--progress-file", str(progress_file)]
    if progress_total is not None:
        cmd += ["--progress-total", str(progress_total)]
    if run_label is not None:
        cmd += ["--run-label", run_label]
    if args.secrets_config:
        cmd += ["--secrets-config", args.secrets_config]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    record_path = score_dir / "eval_record.json"
    if not record_path.is_file():
        raise RuntimeError(
            f"scorer produced no eval_record (exit {proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return json.loads(record_path.read_text())


def aggregate(run_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean + population stdev of each pooled metric across runs.

    Metrics absent from every run (e.g. faithfulness when --faithfulness was not
    passed) are omitted rather than reported as null."""
    agg: dict[str, Any] = {}
    for key in POOLED_KEYS:
        values = [r[key] for r in run_records if r.get(key) is not None]
        if not values and all(key not in r for r in run_records):
            continue
        agg[key] = {
            "mean": statistics.fmean(values) if values else None,
            "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "runs": values,
        }
    return agg


def sum_usage(run_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum tested-API and judge token usage across all runs."""
    def zero() -> dict[str, int]:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "requests_with_usage": 0}

    tested, judge = zero(), zero()
    tested_meta: dict[str, Any] = {}
    judge_meta: dict[str, Any] = {}
    for rec in run_records:
        usage = rec.get("usage") or {}
        for src, acc, meta in (("tested_api", tested, tested_meta), ("judge", judge, judge_meta)):
            block = usage.get(src) or {}
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                acc[k] += int(block.get(k) or 0)
            acc["requests_with_usage"] += int(
                block.get("requests_with_usage") or block.get("requests") or 0
            )
            for mk in ("role", "model", "endpoint"):
                if block.get(mk) is not None:
                    meta[mk] = block[mk]
    return {
        "tested_api": {**tested_meta, **tested},
        "judge": {**judge_meta, **judge},
    }


def sum_timing(run_records: list[dict[str, Any]], rollout_seconds: list[float]) -> dict[str, Any]:
    """Sum wall-clock seconds across runs: candidate rollout (measured here) and
    the scorer's judge phase (from each run's eval_record timing)."""
    judge = round(sum(
        (rec.get("timing") or {}).get("judge_seconds") or 0.0 for rec in run_records
    ), 3)
    rollout = round(sum(rollout_seconds), 3)
    return {
        "rollout_seconds": rollout,
        "judge_seconds": judge,
        "total_seconds": round(rollout + judge, 3),
    }


def main() -> int:
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    )

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != "DiverseSumm" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("DiverseSumm runner requires enabled dataset_id='DiverseSumm'")

    # Resolve rollout config (candidate model/endpoint) exactly as self_eval does.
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

    if not input_path.is_file():
        raise ValueError(f"input is not a file: {input_path}")
    rows = se.load_rows(
        input_path, config["fields"],
        require_judge_prompt=config["judge"]["input_mode"] == "prompt_answer_reference",
        judge_prompt_from=config["judge"]["judge_prompt_from"],
        rollout_prompt_template=config["rollout"]["prompt_template"],
        require_translation_fields=(
            config["judge"]["input_mode"] == "translation_source_reference"
        ),
        metadata_fields=config["metadata_fields"],
        metadata_optional_fields=config["metadata_optional_fields"],
    )
    selected = se.select_rows(rows, config["sampling"]["max_samples"], config["sampling"]["seed"])
    if args.limit is not None:
        selected = selected[: args.limit]

    rollout_settings = config["rollout"]
    plan = {
        "status": "planned",
        "dataset_id": dataset_id,
        "runs": args.runs,
        "faithfulness": args.faithfulness,
        "selected_count": len(selected),
        "rollout": {
            "host": se.endpoint_host(rollout_settings["api_base"]),
            "model": rollout_settings["model"],
            "temperature": rollout_settings.get("temperature"),
            "top_p": rollout_settings.get("top_p"),
            "max_tokens": rollout_settings.get("max_tokens"),
        },
        "judge": {
            "host": se.endpoint_host(config["judge"]["api_base"]),
            "model": config["judge"]["model"],
        },
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    # Secrets / model check (once, up front).
    secrets_path = (
        Path(args.secrets_config).expanduser().resolve() if args.secrets_config
        else SCRIPT_DIR.parent / "configs" / "secrets.json"
    )
    keys = se.load_secrets_config(secrets_path)
    rollout_secret = se.get_secret(rollout_settings, keys)
    judge_secret = se.get_secret(config["judge"], keys)
    all_secrets = [v for v in (rollout_secret, judge_secret) if v]
    if not args.skip_model_check:
        se.validate_model(rollout_settings, rollout_secret, all_secrets)
        se.validate_model(config["judge"], judge_secret, all_secrets)

    if output_dir is None:
        output_dir = se.default_output_dir(dataset_id, rollout_settings["model"])
    output_dir.mkdir(parents=True, exist_ok=False)
    # Judge denominator: one Coverage-Likert call per story per run.
    _progress_total = len(selected) * args.runs
    _progress_file = output_dir / "progress.log"
    progress = se.ProgressLog(
        _progress_file, _progress_total, dataset_id,
        rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
        config["judge"].get("model"), se.endpoint_host(config["judge"]["api_base"]),
        total_note=f"({len(selected)} items × {args.runs} run{'s' if args.runs != 1 else ''})",
    )
    run_records: list[dict[str, Any]] = []
    rollout_seconds: list[float] = []
    for k in range(1, args.runs + 1):
        run_dir = output_dir / f"run_{k}"
        rollout_path, r_seconds = do_rollout(
            selected, rollout_settings, rollout_secret, all_secrets,
            run_dir, rollout_settings["model"], progress, f"run{k}",
        )
        rollout_seconds.append(r_seconds)
        score_dir = run_dir / "score"
        record = score_run(args, rollout_path, score_dir,
                           _progress_file, _progress_total, f"run{k}")
        redo_rounds = 0
        # Auto-redo a run that did not fully succeed: re-roll only its failed
        # stories (reuse the rest), merge, re-score \u2014 up to MAX_REDO_ROUNDS.
        if record.get("status") != "succeeded":
            record, redo_secs, redo_rounds = auto_redo_run(
                args, selected, rollout_settings, rollout_secret, all_secrets,
                run_dir, rollout_path, record, dataset_id,
                se.endpoint_host(config["judge"]["api_base"]), config["judge"]["model"],
            )
            rollout_seconds.append(sum(redo_secs))
        record["redo_rounds"] = redo_rounds
        run_records.append(record)

    all_ok = all(r.get("status") == "succeeded" for r in run_records)
    any_scored = any(r.get("status") in ("succeeded", "partial") for r in run_records)
    aggregated = aggregate(run_records)
    summary = {
        "schema_version": "1.0",
        "status": "succeeded" if all_ok else ("partial" if any_scored else "failed"),
        "dataset_id": dataset_id,
        "runs": args.runs,
        "faithfulness": args.faithfulness,
        "selected_items": len(selected),
        "run_status": [r.get("status") for r in run_records],
        "coverage": min((r.get("coverage") for r in run_records
                         if r.get("coverage") is not None), default=None),
        "aggregate": aggregated,
        "per_run": [
            {"run": i + 1,
             **{k: run_records[i].get(k) for k in POOLED_KEYS if k in run_records[i]},
             "status": run_records[i].get("status"),
             "redo_rounds": run_records[i].get("redo_rounds", 0),
             "successful_items": run_records[i].get("successful_items"),
             "failed_items": run_records[i].get("failed_items")}
            for i in range(len(run_records))
        ],
        "usage": sum_usage(run_records),
        "timing": sum_timing(run_records, rollout_seconds),
        "rollout": plan["rollout"],
        "judge": plan["judge"],
    }
    se.write_json(output_dir / "eval_record.json", summary)
    se.append_summary_footer(_progress_file, summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

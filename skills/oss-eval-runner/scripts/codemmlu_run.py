#!/usr/bin/env python3
"""Roll out a candidate model on CodeMMLU, then score accuracy.

CodeMMLU's scoring is **100%% rule-based** (extract the chosen option letter and
compare it to the golden letter) — there is **NO LLM judge**. The generic
``self_eval.py`` single-call judge protocol cannot express that, so CodeMMLU uses
this dedicated orchestrator: it rolls out every item (the official zeroshot
completion-style prompt baked into each prepared row, sent as one user message)
with ``self_eval.run_rollout`` in a thread pool, writes ``run_manifest.json``
carrying the ``rollout`` block (model + public endpoint) so the scorer can
attribute usage/endpoint, drives one shared ``progress.log``, then
subprocess-invokes ``codemmlu_eval.py`` for scoring.

Decode: ``--temperature`` defaults to **1.0** (user decision 2026-10-09, second
pass, matching the skill's uniform matrix). The official CLI default is greedy
``0.0``; pass ``--temperature 0.0`` to reproduce the on-leaderboard口径. A
sampling run carries run-to-run noise and is not bit-comparable to a greedy
leaderboard number. ``--max-tokens``
defaults to 65536 rather than the official 128: that 128 suits a base model
completing a bare ``"Answer: "`` cue, whereas a chat/reasoning model needs
headroom before it states an option. The dataset config sets
``allow_truncated=true`` so a truncated-but-non-empty reply is still extracted
rather than recorded FAILED.

Design mirrors ``jsonschemabench_run.py``: optional failed-sample redo (default
OFF, ``--max-redo-rounds N`` to enable) and ``--runs N`` (default 1) for a
multi-run average. Any redo/extra run reuses the SAME decode temperature as the
main run (on-leaderboard口径 rule).
"""

from __future__ import annotations

import argparse
import json
import statistics as _stats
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
import codemmlu_eval as ce  # noqa: E402  (per-subset footer helper)

DATASET_ID = "CodeMMLU"
JUDGE_LABEL = "rule-based (official letter extraction)"

# Default decode temperature. The official CLI default is greedy 0.0
# (__main__.py argparse), but the user set this bench's default to 1.0
# (2026-10-09, second pass) to match the skill's uniform decode matrix.
# NOTE: temperature=1.0 is a SAMPLING setting, so a run is NOT bit-comparable to
# a greedy leaderboard number and carries run-to-run noise (measured on gpt-4o:
# ~1.1pp stdev over 72 items; shrinks with sqrt(n) on the full 19,878).
# Pass --temperature 0.0 for the official greedy, on-leaderboard口径.
DEFAULT_TEMPERATURE = 1.0
# Official CLI default is 128, which is sized for base-model completion of a bare
# "Answer: " cue. A chat/reasoning model needs far more room before it states an
# option, so we lift the ceiling; the extracted letter does not depend on it.
DEFAULT_MAX_TOKENS = 65536
MAX_REDO_ROUNDS = 0  # default: auto-redo disabled (--max-redo-rounds N to enable)
DEFAULT_RUNS = 1     # new-bench default (benchmark-onboard §6 ⑦)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="CodeMMLU dataset config JSON")
    parser.add_argument("--rollout-config", help="Rollout config JSON (defaults to <config-dir>/rollout.json)")
    parser.add_argument("--secrets-config", help="Secrets JSON (defaults to configs/secrets.json)")
    parser.add_argument("--output-dir", help="New output directory; defaults to the §4.6 fallback path")
    parser.add_argument("--limit", type=int, help="Roll out only the first N rows (smoke test)")
    parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE,
        help=f"Decode temperature (default {DEFAULT_TEMPERATURE}; pass 0.0 for the "
             "official greedy, leaderboard-comparable run)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help=f"Uniform decode max_tokens for every item (default {DEFAULT_MAX_TOKENS}; "
             "the official CLI uses 128, sized for base-model completion). "
             "Overrides the config rollout.max_tokens.",
    )
    parser.add_argument(
        "--runs", type=int, default=DEFAULT_RUNS,
        help=f"Number of independent rollout+score cycles to average (default {DEFAULT_RUNS})",
    )
    parser.add_argument(
        "--resume-from",
        help="Complete a prior (possibly partial) run: reuse its rollouts.jsonl "
             "and re-roll ONLY the failed items, then re-score the merged set. "
             "Uses the same decode settings as the original run.",
    )
    parser.add_argument(
        "--max-redo-rounds", type=int, default=MAX_REDO_ROUNDS,
        help=f"Cap on automatic failed-sample redo rounds (default {MAX_REDO_ROUNDS}; 0 disables)",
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
) -> list[dict[str, Any]]:
    """Roll out every row with the uniform decode settings."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rollout_path = output_dir / "rollouts.jsonl"

    def run_one(row: dict[str, Any]) -> dict[str, Any]:
        per_item = deepcopy(settings)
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
        sys.executable, str(SCRIPT_DIR / "codemmlu_eval.py"),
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
        raise RuntimeError(f"codemmlu_eval.py failed: {proc.stderr.strip()}")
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
    max_rounds: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[float], int, Path | None]:
    """Re-roll only the failed items up to max_rounds, merging & re-scoring."""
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
            redo_dir / "progress.log", len(failed), DATASET_ID,
            rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
            JUDGE_LABEL, "local",
            total_note=f"(CodeMMLU redo 第 {rnd} 轮：补 {len(failed)} 条失败样本)",
        )
        t0 = time.monotonic()
        fresh = do_rollout(
            redo_rows, rollout_settings, secret, all_secrets, redo_dir / "rollout", prog,
            rollout_settings.get("max_workers", 8), run_label=f"redo{rnd}",
        )
        extra.append(round(time.monotonic() - t0, 3))
        for r in fresh:
            cur_rollouts[r["item_id"]] = r
        merged = sorted(cur_rollouts.values(), key=lambda r: order.get(r["item_id"], 1 << 30))
        merged_path = redo_dir / "rollouts.jsonl"
        se.write_jsonl(merged_path, merged)
        # The scorer reads model/endpoint from <rollouts.jsonl>.parent/run_manifest.json;
        # write one next to the merged file so redo-round records carry
        # usage.tested_api model+endpoint (not null).
        se.write_json(redo_dir / "run_manifest.json", {
            "schema_version": "1.0", "created_at": se.utc_now(),
            "run_type": "codemmlu_redo", "dataset_id": DATASET_ID,
            "rollout": {**se.public_endpoint(rollout_settings),
                        "model": rollout_settings.get("model")},
        })
        score_dir = redo_dir / "scoring"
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
    line = "=" * 68
    print("\n" + line)
    print(f"CodeMMLU 最终指标  —  status = {record.get('status')}")
    print(line)
    cov = record.get("coverage")
    print(f"eval coverage   : {cov if cov is None else round(cov, 4)}  "
          f"({record.get('successful_items')}/{record.get('selected_items')})")
    if record.get("failed_count"):
        print(f"failed          : {record.get('failed_count')}  {record.get('note') or ''}")
    # Scores are stored as 0..1 fractions (framework convention); render as %.
    def _pct(value: Any) -> str:
        return "None" if value is None else f"{float(value) * 100:.2f}%"

    print(f"Accuracy        : {_pct(record.get('accuracy'))}   "
          "(headline, micro over all items)")
    print(f"  syntactic     : {_pct(record.get('syntactic_accuracy'))}")
    print(f"  semantic      : {_pct(record.get('semantic_accuracy'))}")
    print(f"  fundamental   : {_pct(record.get('fundamental_accuracy'))}")
    print(f"macro (9 subs)  : {_pct(record.get('macro_subset_accuracy'))}   "
          "(reference only; leaderboard is micro)")
    unparsable = record.get("unparsable_count")
    if unparsable is not None:
        print(f"unparsable      : {unparsable}")
    by_subset = record.get("accuracy_by_subset") or {}
    if by_subset:
        print("\n--- accuracy by subset ---")
        for subset, entry in by_subset.items():
            if isinstance(entry, dict):
                print(f"  {subset:22} {_pct(entry.get('accuracy'))}   (n={entry.get('total')})")
            else:
                print(f"  {subset:22} {_pct(entry)}")
    variants = record.get("extraction_variants") or {}
    if variants:
        print("\n--- extraction conventions (diagnostic; 'scored' is the metric) ---")
        for name in ("scored", "strict", "official"):
            entry = variants.get(name) or {}
            print(f"  {name:9} {_pct(entry.get('accuracy'))}   "
                  f"no-letter={entry.get('no_letter')}")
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
    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != DATASET_ID or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError(f"CodeMMLU orchestrator requires enabled dataset_id='{DATASET_ID}'")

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
    if isinstance(args.max_tokens, int) and args.max_tokens > 0:
        rollout_settings["max_tokens"] = args.max_tokens

    if not input_path.is_file():
        raise ValueError(f"input is not a file: {input_path}")
    rows = se.load_rows(input_path, config["fields"], metadata_fields=config["metadata_fields"],
                        metadata_optional_fields=config["metadata_optional_fields"])
    selected = se.select_rows(rows, config["sampling"]["max_samples"], config["sampling"]["seed"])
    if args.limit is not None:
        selected = selected[: args.limit]
    return (config_path, dataset_config_path, config, dataset_id, input_path,
            rollout_settings, selected)


def run_one_cycle(
    args: argparse.Namespace,
    output_dir: Path,
    config_path: Path,
    dataset_config_path: Path,
    rollout_settings: dict[str, Any],
    selected: list[dict[str, Any]],
    rollout_secret: str | None,
    all_secrets: list[str],
    progress: se.ProgressLog,
    run_label: str,
) -> dict[str, Any]:
    """One rollout+score (+optional redo) cycle into output_dir. Returns record."""
    t_total0 = time.monotonic()
    manifest = {
        "schema_version": "1.0", "created_at": se.utc_now(),
        "status": "running", "run_type": "codemmlu_rollout",
        "dataset_id": DATASET_ID,
        "input": {"selected_count": len(selected)},
        "rollout": {**se.public_endpoint(rollout_settings), "model": rollout_settings["model"],
                    "temperature": rollout_settings.get("temperature"),
                    "max_tokens": rollout_settings.get("max_tokens")},
    }
    se.write_json(output_dir / "run_manifest.json", manifest)

    t_roll0 = time.monotonic()
    rollouts = do_rollout(
        selected, rollout_settings, rollout_secret, all_secrets, output_dir, progress,
        rollout_settings.get("max_workers", 8), run_label=run_label,
    )
    rollout_seconds = round(time.monotonic() - t_roll0, 3)
    manifest["status"] = "rolled_out"
    manifest["rollout"]["succeeded"] = sum(1 for r in rollouts if r.get("status") == "succeeded")
    manifest["rollout"]["selected"] = len(rollouts)
    se.write_json(output_dir / "run_manifest.json", manifest)

    record = score_subprocess(
        config_path, dataset_config_path, output_dir / "rollouts.jsonl",
        output_dir / "scoring", progress.path, progress.total, run_label, args.limit,
    )
    base_rollouts = {r["item_id"]: r for r in rollouts}
    judg_path = output_dir / "scoring" / "judgments.jsonl"
    base_judg = ({j["item_id"]: j for j in read_jsonl_simple(judg_path)}
                 if judg_path.is_file() else {})

    redo_record, merged, extra_seconds, rounds_run, redo_score_dir = run_redo_rounds(
        output_dir, base_rollouts, base_judg, selected, rollout_settings,
        rollout_secret, all_secrets, config_path, dataset_config_path, args.max_redo_rounds,
    )
    if rounds_run > 0:
        record = redo_record or {}
        se.write_jsonl(output_dir / "rollouts_completed.jsonl", merged)
        if redo_score_dir is not None:
            final_judg = redo_score_dir / "judgments.jsonl"
            if final_judg.is_file():
                se.write_jsonl(output_dir / "judgments_completed.jsonl",
                               read_jsonl_simple(final_judg))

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
    return record


def resume_run(
    args: argparse.Namespace,
    source_dir: Path,
    output_dir: Path,
    config_path: Path,
    dataset_config_path: Path,
    rollout_settings: dict[str, Any],
    selected: list[dict[str, Any]],
    rollout_secret: str | None,
    all_secrets: list[str],
) -> dict[str, Any]:
    """Re-roll only the failed items of a prior run, then re-score the merge."""
    t_total0 = time.monotonic()

    prior_path = source_dir / "rollouts.jsonl"
    if not prior_path.is_file():
        raise ValueError(f"--resume-from has no rollouts.jsonl: {prior_path}")
    prior = {r["item_id"]: r for r in read_jsonl_simple(prior_path)}

    order = {row["item_id"]: i for i, row in enumerate(selected)}
    unknown = [iid for iid in prior if iid not in order]
    if unknown:
        raise ValueError(
            f"--resume-from run covers {len(unknown)} item(s) absent from the "
            f"current dataset config (e.g. {unknown[0]}); the snapshot or scope "
            "differs, so the runs cannot be merged"
        )

    failed_ids = [
        row["item_id"] for row in selected
        if prior.get(row["item_id"], {}).get("status") != "succeeded"
    ]
    reused = len(selected) - len(failed_ids)
    print(f"resume: reusing {reused} succeeded rollout(s), re-rolling {len(failed_ids)}")
    if not failed_ids:
        raise ValueError("--resume-from run has no failed items; nothing to redo")

    manifest = {
        "schema_version": "1.0", "created_at": se.utc_now(),
        "status": "running", "run_type": "codemmlu_resume",
        "dataset_id": DATASET_ID,
        "resumed_from": str(source_dir),
        "input": {"selected_count": len(selected), "reused": reused,
                  "redone": len(failed_ids)},
        "rollout": {**se.public_endpoint(rollout_settings),
                    "model": rollout_settings["model"],
                    "temperature": rollout_settings.get("temperature"),
                    "max_tokens": rollout_settings.get("max_tokens")},
    }
    se.write_json(output_dir / "run_manifest.json", manifest)

    progress = se.ProgressLog(
        output_dir / "progress.log", len(failed_ids), DATASET_ID,
        rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
        JUDGE_LABEL, "local",
        total_note=f"(resume: 补 {len(failed_ids)} 条失败样本，复用 {reused} 条)",
    )

    redo_rows = [selected[order[iid]] for iid in failed_ids]
    t_roll0 = time.monotonic()
    fresh = do_rollout(
        redo_rows, rollout_settings, rollout_secret, all_secrets,
        output_dir / "redo_rollout", progress,
        rollout_settings.get("max_workers", 8), run_label="resume",
    )
    rollout_seconds = round(time.monotonic() - t_roll0, 3)

    merged_map = dict(prior)
    for r in fresh:
        merged_map[r["item_id"]] = r
    merged = sorted(merged_map.values(), key=lambda r: order.get(r["item_id"], 1 << 30))
    se.write_jsonl(output_dir / "rollouts.jsonl", merged)

    still_failed = sum(1 for r in merged if r.get("status") != "succeeded")
    recovered = len(failed_ids) - still_failed
    print(f"resume: recovered {recovered}/{len(failed_ids)}; {still_failed} still failing")

    record = score_subprocess(
        config_path, dataset_config_path, output_dir / "rollouts.jsonl",
        output_dir / "scoring", progress.path, len(selected), "resume", args.limit,
    )

    timing = record.get("timing", {}) or {}
    record["timing"] = {
        "rollout_seconds": rollout_seconds,
        "judge_seconds": timing.get("judge_seconds"),
        "total_seconds": round(time.monotonic() - t_total0, 3),
    }
    record["resumed_from"] = str(source_dir)
    record["resume"] = {
        "reused_rollouts": reused,
        "redone": len(failed_ids),
        "recovered": recovered,
        "still_failed": still_failed,
    }
    se.write_json(output_dir / "eval_record.json", record)
    manifest["status"] = record.get("status")
    manifest["resume"] = record["resume"]
    se.write_json(output_dir / "run_manifest.json", manifest)
    progress.footer(record)
    ce._append_subset_block(progress.path, record)
    return record


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_redo_rounds < 0:
        raise ValueError("--max-redo-rounds must be >= 0")
    if args.runs < 1:
        raise ValueError("--runs must be >= 1")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None

    (config_path, dataset_config_path, config, dataset_id, input_path,
     rollout_settings, selected) = setup(args)

    if args.dry_run:
        plan = {
            "status": "planned", "dataset_id": dataset_id, "selected_count": len(selected),
            "runs": args.runs,
            "scoring": "rule-based (official letter extraction), judge_requests=0",
            "rollout": {
                "host": se.endpoint_host(rollout_settings["api_base"]),
                "model": rollout_settings["model"],
                "temperature": rollout_settings.get("temperature"),
                "max_tokens": rollout_settings.get("max_tokens"),
                "allow_truncated": rollout_settings.get("allow_truncated"),
                "max_workers": rollout_settings.get("max_workers"),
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

    # ---- Resume a prior partial run ---------------------------------------
    if args.resume_from:
        source_dir = Path(args.resume_from).expanduser().resolve()
        if not source_dir.is_dir():
            raise ValueError(f"--resume-from is not a directory: {source_dir}")
        if args.runs != 1:
            raise ValueError("--resume-from cannot be combined with --runs > 1")
        record = resume_run(
            args, source_dir, output_dir, config_path, dataset_config_path,
            rollout_settings, selected, rollout_secret, all_secrets,
        )
        print_summary(record, output_dir)
        print(json.dumps({"status": record.get("status"),
                          "output_dir": str(output_dir),
                          "accuracy": record.get("accuracy"),
                          "resume": record.get("resume")}, ensure_ascii=False))
        return 0 if record.get("status") == "succeeded" else 1

    # ---- Single-run (default) vs multi-run average -------------------------
    if args.runs == 1:
        progress = se.ProgressLog(
            output_dir / "progress.log", len(selected), dataset_id,
            rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
            JUDGE_LABEL, "local",
        )
        record = run_one_cycle(
            args, output_dir, config_path, dataset_config_path, rollout_settings,
            selected, rollout_secret, all_secrets, progress, "run1",
        )
        progress.footer(record)
        ce._append_subset_block(progress.path, record)
        print_summary(record, output_dir)
        print(json.dumps({"status": record.get("status"), "output_dir": str(output_dir),
                          "accuracy": record.get("accuracy")}, ensure_ascii=False))
        return 0 if record.get("status") == "succeeded" else 1

    # Multi-run: one shared top-level progress.log, denominator = items x runs.
    shared_progress = se.ProgressLog(
        output_dir / "progress.log", len(selected) * args.runs, dataset_id,
        rollout_settings.get("model"), se.endpoint_host(rollout_settings["api_base"]),
        JUDGE_LABEL, "local",
        total_note=f"({args.runs} 次独立 cycle 求均值)",
    )
    per_run_records: list[dict[str, Any]] = []
    for k in range(1, args.runs + 1):
        run_dir = output_dir / f"run_{k}"
        run_dir.mkdir(parents=True, exist_ok=False)
        rec = run_one_cycle(
            args, run_dir, config_path, dataset_config_path, rollout_settings,
            selected, rollout_secret, all_secrets, shared_progress, f"run{k}",
        )
        per_run_records.append(rec)

    # Pool into the shape render_summary_footer expects: an 'aggregate' block of
    # {key: {mean, stdev, runs}}. se._aggregate_runs only pools _POOLED_KEYS
    # (which excludes the CodeMMLU-specific accuracy keys), so build those here
    # and merge, keeping se's generic pooling for coverage.
    def _agg_block(key: str) -> dict[str, Any]:
        vals = [r[key] for r in per_run_records if r.get(key) is not None]
        return {
            "mean": _stats.fmean(vals) if vals else None,
            "stdev": _stats.pstdev(vals) if len(vals) > 1 else 0.0,
            "runs": vals,
        }

    aggregate = se._aggregate_runs(per_run_records)
    for _k in ("accuracy", "syntactic_accuracy", "semantic_accuracy",
               "fundamental_accuracy", "macro_subset_accuracy"):
        aggregate[_k] = _agg_block(_k)

    all_ok = all(r.get("status") == "succeeded" for r in per_run_records)
    any_ok = any(r.get("status") in {"succeeded", "partial"} for r in per_run_records)
    pooled = {
        "schema_version": "1.0",
        "status": "succeeded" if all_ok else ("partial" if any_ok else "failed"),
        "dataset_id": dataset_id,
        "runs": args.runs,
        "selected_items": per_run_records[0].get("selected_items"),
        "run_status": [r.get("status") for r in per_run_records],
        "failed_count": sum((r.get("failed_count") or 0) for r in per_run_records),
        "truncated_count": sum((r.get("truncated_count") or 0) for r in per_run_records),
        "rollout_failures": sum((r.get("rollout_failures") or 0) for r in per_run_records),
        "judge_failures": sum((r.get("judge_failures") or 0) for r in per_run_records),
        "unparsable_count": sum((r.get("unparsable_count") or 0) for r in per_run_records),
        "coverage": min((r.get("coverage") for r in per_run_records
                         if r.get("coverage") is not None), default=None),
        "metric_name": "accuracy",
        "aggregate": aggregate,
        # headline means exposed at top level too (handy for programmatic reads)
        "accuracy": aggregate["accuracy"]["mean"],
        "syntactic_accuracy": aggregate["syntactic_accuracy"]["mean"],
        "semantic_accuracy": aggregate["semantic_accuracy"]["mean"],
        "fundamental_accuracy": aggregate["fundamental_accuracy"]["mean"],
        "macro_subset_accuracy": aggregate["macro_subset_accuracy"]["mean"],
        "per_run": [
            {"run": i + 1, "status": per_run_records[i].get("status"),
             "failed_count": per_run_records[i].get("failed_count"),
             "redo_rounds": per_run_records[i].get("redo_rounds_run", 0),
             "accuracy": per_run_records[i].get("accuracy"),
             "accuracy_by_subset": per_run_records[i].get("accuracy_by_subset")}
            for i in range(len(per_run_records))
        ],
        "usage": se._sum_runs_usage(per_run_records),
        "timing": se._sum_runs_timing(per_run_records),
        "artifacts": {"runs": [str(output_dir / f"run_{k}") for k in range(1, args.runs + 1)]},
    }
    se.write_json(output_dir / "eval_record.json", pooled)
    shared_progress.footer(pooled)
    ce._append_subset_block(shared_progress.path, pooled)
    print_summary(pooled, output_dir)
    print(json.dumps({"status": pooled.get("status"), "output_dir": str(output_dir),
                      "accuracy": pooled.get("accuracy")}, ensure_ascii=False))
    return 0 if pooled.get("status") == "succeeded" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

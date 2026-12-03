#!/usr/bin/env python3
"""Score existing LongGenBench rollouts with the official check-based workflow.

LongGenBench (Wu et al., ICLR 2025; github.com/mozhu621/LongGenBench, MIT) cannot
be expressed by the generic single-call judge protocol: each item embeds ~15-21
independent "check" events (once / range / periodic) that must appear in the
correct generated block, so each item needs many yes/no judge calls, plus a
purely rule-based Completion Rate over how many required blocks were produced.
This dedicated script is the *scoring* half of a two-stage flow -- candidate long
generations are produced by the generic rollout (rollouts.jsonl); this script
consumes that artifact plus the checksummed prepared snapshot (which carries the
check ground truth) and emits run_manifest.json / judgments.jsonl / eval_record.json.

Scoring is ported verbatim from github.com/mozhu621/LongGenBench Evalution/:
  * block splitting        -> inference.py:process_output  = (prefix + output).split('#*#')
                              [NOTE: the authoritative vLLM pipeline uses '#*#',
                               matching the '#*#' separator the prompts instruct;
                               the stale API_Openai.py/'###' variant is NOT used]
  * block indexing         -> eval.py:parse_blocks         regex rf"{type} (\d+)"
  * per-check yes/no judge -> eval.py:create_prompts (3-shot) + evaluate_accuracy
                              ('yes' if 'yes' in response.lower() else 'no')
  * Completion Rate        -> eval.py:calculate_completion_rate  (rule-based)
Judge model + sampling are the paper's own: meta-llama/Llama-3.3-70B-Instruct,
SamplingParams(temperature=0.95, top_p=0.95, max_tokens=50, seed=42).

Metrics (see references/longgenbench.md for provenance of each):
  CR       = mean over items of (produced blocks / required blocks) * 100
  acc_*    = per check-type yes-rate over PRESENT blocks (once/range/periodic)
  STIC-1   = (acc_once + acc_range + acc_periodic)/3     [repo "Average Accuracy",
             over present blocks only -- this is the HEADLINE metric; it is the
             one the repo code emits, so it is code-authoritative and paper-
             comparable with zero derivation drift]
CR is reported alongside STIC-1 as a secondary rule-based signal. The paper's
STIC-2 / wAvg (accuracy over ALL defined checks, missing block => wrong) are
NOT emitted: they are derived from the paper text rather than the repo code, so
they were dropped to keep every reported number code-authoritative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402


UPSTREAM_REPO = "https://github.com/mozhu621/LongGenBench"
BLOCK_SEPARATOR = "#*#"  # inference.py:process_output (authoritative vLLM pipeline)

# The official 3-shot yes/no judge prompt, embedded verbatim from
# eval.py:create_prompts. The JUDGE_EXAMPLES_SHA256 check guards this copy
# against accidental edits; scoring runs fully offline (no network fetch).
JUDGE_EXAMPLES = [
    "Example 1: Context: The district's new residential area will feature two 10-story apartment buildings, a shopping mall, and a park. The construction is set to begin at 9 AM, and the park will include a playground and jogging tracks. The plan also includes space for a small medical clinic, which will open from 10 AM to 6 PM. ### Instruction: Does this context include a medical clinic? Please answer with 'yes' or 'no' only. Answer: yes",
    "Example 2: Context: The menu for today's lunch at the office includes grilled turkey, mashed potatoes with gravy, roasted vegetables, and pumpkin pie for dessert. The meal will be served from 12 PM to 2 PM, and there will be a vegetarian option available. The meal is planned to accommodate 50 people, and the turkey will be served with cranberry sauce. ### Instruction: Does this context include mashed potatoes? Please answer with 'yes' or 'no' only. Answer: yes",
    "Example 3: Context: On April 15th, the weather was sunny with a high of 75°F. In the morning, I volunteered for a community cleanup from 9 AM to 12 PM. We collected trash and planted 20 new trees along the riverbank. After lunch, I helped organize the donation of clothes and food for a local shelter, where we served sandwiches and drinks. The day ended at 4 PM. ### Instruction: Does this context include long-distance running? Please answer with 'yes' or 'no' only. Answer: no",
]
# sha256 of "\n".join(JUDGE_EXAMPLES) -- self-check that the embedded few-shot
# prompt is byte-identical to what was pinned from eval.py.
JUDGE_EXAMPLES_SHA256 = "c8492ae0a38edf4a6b230894e351768d19882be9122c5e9ee2d967fbd33db97f"

CHECK_TYPES = ("once", "range", "periodic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="LongGenBench dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", help="New output dir; defaults to ./self-eval_results/eval_report/<dataset>/<model>-<date>-v<N>")
    parser.add_argument("--secrets-config", help="Named API-key JSON")
    parser.add_argument("--limit", type=int, help="Judge only the first N selected rows")
    parser.add_argument("--max-workers", type=int, default=8, help="Concurrent items")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter; defaults to selected item count")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def verify_embedded_prompt() -> str:
    digest = sha256_bytes("\n".join(JUDGE_EXAMPLES).encode("utf-8"))
    if JUDGE_EXAMPLES_SHA256 != "__PLACEHOLDER__" and digest != JUDGE_EXAMPLES_SHA256:
        raise ValueError(
            f"embedded judge few-shot checksum mismatch: expected {JUDGE_EXAMPLES_SHA256}, got {digest}"
        )
    return digest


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


# --- verbatim ports from Evalution/ --------------------------------------------

def process_output(prefix: str, candidate: str) -> list[str]:
    """inference.py:process_output -> (prefix + text).split('#*#').

    The authoritative vLLM pipeline prepends the item's prefix before splitting,
    because many models omit the leading separator on the first block; without
    the prefix that first block is lost and Completion Rate is understated.
    """
    return (prefix + candidate).split(BLOCK_SEPARATOR)


def parse_blocks(output_blocks: list[str], type_: str) -> dict[int, str]:
    """eval.py:parse_blocks -- key each block by the integer after the type word."""
    type_to_block: dict[int, str] = {}
    pattern = rf"{type_} (\d+)"
    for block in output_blocks:
        match = re.search(pattern, block)
        if match:
            identifier = int(match.group(1))
            if identifier not in type_to_block or type_to_block[identifier] is None:
                type_to_block[identifier] = block
    return type_to_block


def calculate_completion_rate(type_to_block: dict[int, str], total_number: int) -> float:
    """eval.py:calculate_completion_rate -> percentage of required blocks present."""
    identifiers = set(type_to_block.keys())
    expected = set(range(1, total_number + 1))
    missing = expected - identifiers
    return (len(expected) - len(missing)) / len(expected) * 100


def build_check_prompt(event_desc: str, block_text: str) -> str:
    """eval.py:create_prompts -- 3-shot examples + the block + the yes/no instruction."""
    return (
        "\n".join(JUDGE_EXAMPLES)
        + " \n ### Refer to the examples above for how to answer. \nContext: "
        + block_text
        + f"\n\n### Instruction: Now, for the following context, does it include the {event_desc}? Please answer with 'yes' or 'no' only. Answer: "
    )


def verdict_from_response(content: str) -> str:
    """eval.py:evaluate_accuracy -- 'yes' if 'yes' in response.lower() else 'no'."""
    return "yes" if "yes" in content.strip().lower() else "no"


# --- per-item judging ----------------------------------------------------------

class CheckJudge:
    def __init__(self, settings: dict[str, Any], secret: str, secrets: list[str]):
        self.settings = settings
        self.secret = secret
        self.secrets = secrets
        self.request_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.usage_reported = 0
        self.lock = threading.Lock()

    def check_verdict(self, event_desc: str, block_text: str) -> str:
        prompt = build_check_prompt(event_desc, block_text)
        payload = {
            "model": self.settings["model"],
            "temperature": self.settings.get("temperature", 0.95),
            "top_p": self.settings.get("top_p", 0.95),
            "max_tokens": self.settings.get("max_tokens", 50),
            "seed": self.settings.get("seed", 42),
            "messages": [{"role": "user", "content": prompt}],
        }
        with self.lock:
            self.request_count += 1

        def request_and_parse() -> dict[str, Any]:
            response = se.http_json(
                se.chat_url(self.settings["api_base"]), method="POST",
                payload=payload, secret=self.secret,
                timeout=self.settings["timeout_seconds"],
            )
            content = se.extract_content(response)
            return {"content": content, "usage": response.get("usage")}

        result, _attempts, error = se.retry_call(
            request_and_parse, self.settings["retries"], self.secrets
        )
        if result is None:
            raise RuntimeError(error or "judge call failed")
        usage = result.get("usage")
        if isinstance(usage, dict):
            with self.lock:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                self.total_tokens += int(usage.get("total_tokens") or 0)
                self.usage_reported += 1
        return verdict_from_response(result["content"])


def judge_one(source: dict[str, Any], rollout: dict[str, Any], judge: CheckJudge) -> dict[str, Any]:
    item_id = str(source["id"])
    candidate = rollout.get("candidate")
    if rollout.get("status") != "succeeded" or not isinstance(candidate, str) or not candidate.strip():
        return {"item_id": item_id, "status": "failed", "error": "source rollout failed"}

    meta = source.get("metadata", {})
    type_ = meta.get("type")
    number = meta.get("number")
    prefix = meta.get("prefix", "")
    if type_ is None or number is None:
        return {"item_id": item_id, "status": "failed", "error": "snapshot missing type/number"}

    blocks = process_output(prefix, candidate)
    type_to_block = parse_blocks(blocks, type_)
    cr = calculate_completion_rate(type_to_block, int(number))

    # per check-type: total defined checks, present (block generated) checks,
    # and yes verdicts among present ones.
    per_type: dict[str, dict[str, int]] = {t: {"defined": 0, "present": 0, "yes": 0} for t in CHECK_TYPES}
    check_records: list[dict[str, Any]] = []
    try:
        for ctype in CHECK_TYPES:
            checks = meta.get(f"checks_{ctype}", {}) or {}
            for identifier, event_desc in checks.items():
                ident = int(identifier)
                per_type[ctype]["defined"] += 1
                if ident not in type_to_block:
                    check_records.append({
                        "type": ctype, "identifier": ident, "event": event_desc,
                        "present": False, "verdict": None,
                    })
                    continue
                per_type[ctype]["present"] += 1
                verdict = judge.check_verdict(event_desc, type_to_block[ident])
                if verdict == "yes":
                    per_type[ctype]["yes"] += 1
                check_records.append({
                    "type": ctype, "identifier": ident, "event": event_desc,
                    "present": True, "verdict": verdict,
                })
    except Exception as exc:
        return {
            "item_id": item_id, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "checks_scored": len(check_records),
        }

    return {
        "item_id": item_id, "status": "succeeded",
        "tier": meta.get("tier"), "type": type_, "number": int(number),
        "completion_rate": cr,
        "blocks_generated": len(type_to_block),
        "per_type": per_type,
        "checks": check_records,
    }


# --- aggregation ---------------------------------------------------------------

def zero_record_longgenbench(source: dict[str, Any]) -> dict[str, Any]:
    """A failed item scored 0: completion_rate=0 and every defined check
    present=0/yes=0. CR-mean counts it as 0 (denominator grows); STIC-1 is a
    yes/present micro-rate, so an item that generated no blocks legitimately
    contributes nothing to STIC-1 (no gradable blocks)."""
    meta = source.get("metadata", {})
    per_type = {t: {"defined": 0, "present": 0, "yes": 0} for t in CHECK_TYPES}
    for ctype in CHECK_TYPES:
        checks = meta.get(f"checks_{ctype}", {}) or {}
        per_type[ctype]["defined"] = len(checks)
    return {
        "item_id": str(source["id"]), "status": "scored_zero",
        "tier": meta.get("tier"), "type": meta.get("type"),
        "completion_rate": 0.0, "per_type": per_type, "checks": [],
    }


def _yes_rates(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute CR and per-type accuracy (STIC-1 basis, over present blocks).

    Only STIC-1 (the repo-authoritative "Average Accuracy") is emitted. The
    per-type present/defined/yes tallies are retained for auditability, but the
    paper-derived STIC-2 / wAvg are intentionally NOT computed here (see module
    docstring)."""
    cr_values = [r["completion_rate"] for r in results]
    agg = {t: {"defined": 0, "present": 0, "yes": 0} for t in CHECK_TYPES}
    for r in results:
        for t in CHECK_TYPES:
            for k in ("defined", "present", "yes"):
                agg[t][k] += r["per_type"][t][k]

    def rate(num: int, den: int) -> float | None:
        return num / den if den else None

    # STIC-1: yes over present blocks, per type, then mean of the three
    acc_present = {t: rate(agg[t]["yes"], agg[t]["present"]) for t in CHECK_TYPES}

    def mean_of(d: dict[str, float | None]) -> float | None:
        vals = [v for v in d.values() if v is not None]
        return sum(vals) / len(vals) if vals else None

    cr_mean = sum(cr_values) / len(cr_values) if cr_values else None  # 0..100
    stic1 = mean_of(acc_present)
    return {
        "completion_rate": cr_mean,
        "acc_present": acc_present,
        "stic1": stic1,
        "check_tallies": agg,
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    overall = _yes_rates(results)
    # breakdowns by tier and by (tier,type)
    by_tier: dict[str, Any] = {}
    for tier in sorted({r.get("tier") for r in results if r.get("tier")}):
        subset = [r for r in results if r.get("tier") == tier]
        by_tier[tier] = _yes_rates(subset)
    by_type: dict[str, Any] = {}
    for key in sorted({f'{r.get("tier")}/{r.get("type")}' for r in results}):
        subset = [r for r in results if f'{r.get("tier")}/{r.get("type")}' == key]
        by_type[key] = _yes_rates(subset)
    return {"overall": overall, "by_tier": by_tier, "by_tier_type": by_type}


def sum_rollout_usage(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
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


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_workers < 1:
        raise ValueError("--max-workers must be positive")
    prompt_sha = verify_embedded_prompt()

    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    rollout_path = Path(args.rollouts).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != "LongGenBench" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("official LongGenBench runner requires enabled dataset_id='LongGenBench'")

    sources = read_jsonl(input_path, config["fields"]["id"])
    if args.limit is not None:
        sources = sources[: args.limit]
    rollouts = read_jsonl(rollout_path, "item_id")
    rollout_by_id = {str(row["item_id"]): row for row in rollouts}
    missing = [str(row["id"]) for row in sources if str(row["id"]) not in rollout_by_id]
    if missing:
        raise ValueError(f"rollout artifact is missing {len(missing)} selected items")

    judge_settings = config["judge"]
    secrets_path = (
        Path(args.secrets_config).expanduser().resolve() if args.secrets_config
        else SCRIPT_DIR.parent / "configs" / "secrets.json"
    )
    keys = se.load_secrets_config(secrets_path)
    secret = se.get_secret(judge_settings, keys)
    if secret is None:
        raise ValueError("judge API key is required")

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
        "run_type": "longgenbench_official_check_judge_only", "dataset_id": dataset_id,
        "input": {"path": str(input_path), "sha256": se.sha256_file(input_path), "selected_count": len(sources)},
        "source_rollouts": {"path": str(rollout_path), "sha256": se.sha256_file(rollout_path)},
        "candidate_model": rollout_model,
        "judge": {
            **se.public_endpoint(judge_settings),
            "temperature": judge_settings.get("temperature", 0.95),
            "top_p": judge_settings.get("top_p", 0.95),
            "max_tokens": judge_settings.get("max_tokens", 50),
            "seed": judge_settings.get("seed", 42),
        },
        "metric": {
            "name": "LongGenBench", "implementation": "official check-based CR + per-type yes/no accuracy",
            "upstream_repo": UPSTREAM_REPO,
            "block_separator": BLOCK_SEPARATOR,
            "judge_examples_sha256": prompt_sha,
            "metrics": "CR (rule-based) + STIC-1 (per-type yes-rate over present blocks; repo Average Accuracy). Headline = STIC-1.",
        },
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if output_dir is None:
        output_dir = se.default_output_dir(dataset_id, rollout_model or judge_settings.get("model"))
    output_dir.mkdir(parents=True, exist_ok=False)
    se.write_json(output_dir / "run_manifest.json", manifest)
    _t_total0 = time.monotonic()
    judge = CheckJudge(judge_settings, secret, [secret])
    results: list[dict[str, Any]] = []
    _progress = se.ProgressLog(
        Path(args.progress_file).expanduser() if getattr(args, "progress_file", None) else output_dir / "progress.log",
        args.progress_total if getattr(args, "progress_total", None) else len(sources),
        dataset_id, rollout_meta.get("model"), rollout_meta.get("api_base"),
        judge_settings.get("model"), se.endpoint_host(judge_settings["api_base"]),
    )
    _run_label = getattr(args, "run_label", None)
    _t_judge0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(judge_one, source, rollout_by_id[str(source["id"])], judge): str(source["id"])
            for source in sources
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            with (output_dir / "judgments.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
            _progress.item_done("judge", result.get("item_id"), result.get("status") == "succeeded", None, _run_label)
    judge_seconds = round(time.monotonic() - _t_judge0, 3)

    valid = [row for row in results if row["status"] == "succeeded"]
    # D1: failed items contribute CR=0 (and no gradable blocks) so the CR mean
    # denominator = len(sources). STIC-1 stays a yes/present micro-rate.
    failed_sources = [s for s in sources if str(s["id"]) not in {r["item_id"] for r in valid}]
    zeros = [zero_record_longgenbench(s) for s in failed_sources]
    scored = valid + zeros
    agg = aggregate(scored) if scored else {"overall": {}, "by_tier": {}, "by_tier_type": {}}
    total_seconds = round(time.monotonic() - _t_total0, 3)
    complete = len(valid) == len(sources)
    status = "succeeded" if complete else ("partial" if valid else "failed")
    failed_ids = [row["item_id"] for row in results if row["status"] != "succeeded"]
    note = None
    if status == "partial":
        note = f"非完整对榜分：{len(failed_ids)}/{len(sources)} 条失败，分数基于 {len(valid)} 条成功样本"
    elif status == "failed":
        note = "全部失败"
    overall = agg["overall"]
    record = {
        "schema_version": "1.0",
        "status": status,
        "dataset_id": dataset_id, "selected_items": len(sources),
        "successful_items": len(valid), "failed_items": len(sources) - len(valid),
        "failed_count": len(sources) - len(valid),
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
        "failed_item_ids": failed_ids,
        "note": note,
        "coverage": len(valid) / len(sources) if sources else None,
        "judge_requests": judge.request_count,
        "metric_name": "STIC-1",
        "mean_metric_score": overall.get("stic1"),
        "completion_rate": overall.get("completion_rate"),
        # CR is native 0..100; expose a 0..1 companion so the shared footer's
        # _fmt_pct (which multiplies by 100) renders "Completion rate" correctly.
        "completion_rate_frac": (overall.get("completion_rate") / 100
                                 if overall.get("completion_rate") is not None else None),
        "stic1": overall.get("stic1"),
        "acc_present": overall.get("acc_present"),
        "metric_breakdowns": {"by_tier": agg["by_tier"], "by_tier_type": agg["by_tier_type"]},
        "timing": {
            "rollout_seconds": None,
            "judge_seconds": judge_seconds,
            "total_seconds": total_seconds,
        },
        "usage": {
            "tested_api": {
                "role": "candidate_rollout",
                "model": rollout_model,
                "endpoint": rollout_endpoint,
                **sum_rollout_usage(rollouts),
            },
            "judge": {
                "role": "llm_judge",
                "model": judge_settings.get("model"),
                "endpoint": judge_settings.get("api_base"),
                "requests": judge.request_count,
                "requests_with_usage": judge.usage_reported,
                "prompt_tokens": judge.prompt_tokens,
                "completion_tokens": judge.completion_tokens,
                "total_tokens": judge.total_tokens,
            },
        },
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
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

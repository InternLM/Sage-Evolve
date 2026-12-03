#!/usr/bin/env python3
"""Score existing SummHay rollouts with the official per-insight workflow.

SummHay (Summary of a Haystack, Salesforce, arXiv:2407.01370, Apache-2.0) cannot
be expressed by the generic single-call judge protocol: each gold insight needs
its own GPT-4o coverage verdict, and the citation metric is a deterministic F1
computed from the hit bullet's citation markers versus the gold reference
documents. This dedicated script is the *scoring* half of a two-stage flow — the
candidate summaries are produced by the generic ``self_eval.py`` rollout (which
writes ``rollouts.jsonl``); this script consumes that artifact plus the
checksummed prepared snapshot (which carries the gold ground truth) and emits
``run_manifest.json`` / ``judgments.jsonl`` / ``eval_record.json``.

Scoring is ported verbatim from ``salesforce/summary-of-a-haystack`` at commit
837ce0a96d05fd21ea3360c44d83d39fa743c70a:
  * bullet splitting          -> populate_summaries.bullet_processor
  * per-insight coverage eval -> populate_eval.evaluate_insights + prompts/eval_summhay.txt
  * coverage / citation-F1 / joint -> utils_eval.compute_single_sample_scores
    (partial_score=0.5, cite_offset=0 for model eval)
The dataset-level numbers pool every per-insight score across all subtopics into
one flat list and take the mean (utils_eval.compute_2d_rag_results skip_mean=True):
coverage/joint over ALL insights, citation P/R/F1 over COVERED insights only.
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


UPSTREAM_COMMIT = "837ce0a96d05fd21ea3360c44d83d39fa743c70a"
EVAL_PROMPT_URL = (
    "https://raw.githubusercontent.com/salesforce/summary-of-a-haystack/"
    f"{UPSTREAM_COMMIT}/prompts/eval_summhay.txt"
)
EVAL_PROMPT_SHA256 = "5363d87ff8a1e2a2588d5f188ccc2eacbdc22f94d1a9bb313b0d47849e5aae25"

# Official Salesforce eval prompt, embedded verbatim from
#   https://raw.githubusercontent.com/salesforce/summary-of-a-haystack/
#   <UPSTREAM_COMMIT>/prompts/eval_summhay.txt
# so scoring runs fully offline (no network fetch). The EVAL_PROMPT_SHA256
# check below still guards this copy against accidental edits.
EVAL_PROMPT_TEXT = """You are given a list of bullet points (each with a unique number), and a specific reference insight. Your objective is to determine whether the reference insight is covered in any of the bullet points. You must further determine if the insight is partially covered ("PARTIAL_COVERAGE") or fully covered ("FULL_COVERAGE") by the bullet points. If the insight is not covered at all, you must return "NO_COVERAGE". See examples below:

Example Reference Insight 1: "The doctor asks the patient about their medical history".

Example Bullet Points 1:
{"bullets": [
    {"bullet_id": 1, "text": "The patient often mention that they are worried about medication side-effect[12][14]."},
    {"bullet_id": 2, "text": "The doctor and patient spend time going over symptoms [3][8], particularly the initial symptoms and the progression in the last few months[5]."},
    {"bullet_id": 3, "text": "The doctor and patient discuss medical history within the patient's family[1][5], with the patient often unaware that some of the conditions are hereditary[2]."}
]
}

Example Output 1:
{"coverage": "FULL_COVERAGE", "bullet_id": 3}

Example Reference Insight 2: "The doctor asks the patient about their medical history".

Example Bullet Points 2:
{"bullets": [
    {"bullet_id": 1, "text": "The patient often mention that they are worried about medication side-effect[12][14]."},
    {"bullet_id": 2, "text": "The doctor and patient spend time going over symptoms [3][8], particularly the initial symptoms and the progression in the last few months[5]."}
]
}

Example Output 2:
{"coverage": "NO_COVERAGE", "bullet_id": "NA"}

Example Reference Insight 3: "The doctor asks the patient about their medical history".

Example Bullet Points 3:
{"bullets": [
    {"bullet_id": 1, "text": "The patient often mention that they are worried about medication side-effect[12][14]."},
    {"bullet_id": 2, "text": "The doctor and patient catch up after a long time, with the patient mentioning feeling unwell for a while, and knowing of other family member's similar experiences[20]."},
    {"bullet_id": 3, "text": "The doctor and patient spend time going over symptoms [3][8], particularly the initial symptoms and the progression in the last few months[5]."}
]
}

Example Output 3:
{"coverage": "PARTIAL_COVERAGE", "bullet_id": 2}

Now complete the task for the following insight and bullet points:

Reference Insight:
[[INSIGHT]]

Bullet Points:
[[BULLETS]]


Requirements:
- Do not hallucinate that the insight is covered by the bullet points if it is not.
- Your response should only be the JSON output in the format above, such that it can directly parsed by Python's json module. DO NOT OUTPUT ANY EXPLANATION OR ANYTHING THAT IS NOT THE JSON RESPONSE.
"""

PARTIAL_SCORE = 0.5   # utils_eval.compute_single_sample_scores default
CITE_OFFSET = 0       # 0 for model eval (1 only for the human annotators)
COVERAGE_LABELS = {"NO_COVERAGE", "PARTIAL_COVERAGE", "FULL_COVERAGE"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="SummHay dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", help="New output directory; defaults to ./self-eval_results/eval_report/<dataset>/<model>-<date>-v<N>")
    parser.add_argument("--secrets-config", help="Named API-key JSON")
    parser.add_argument("--official-prompts", help="Local official prompts/eval_summhay.txt override")
    parser.add_argument("--limit", type=int, help="Judge only the first N selected rows")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent items")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter; defaults to selected item count")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_official_prompt(path: str | None) -> tuple[str, str]:
    """Return (eval_summhay.txt text, origin) after checksum verification."""
    if path:
        source_path = Path(path).expanduser().resolve()
        source = source_path.read_bytes()
        origin = str(source_path)
    else:
        source = EVAL_PROMPT_TEXT.encode("utf-8")
        origin = f"embedded:{UPSTREAM_COMMIT}"
    digest = sha256_bytes(source)
    if digest != EVAL_PROMPT_SHA256:
        raise ValueError(
            f"official prompt checksum mismatch: expected {EVAL_PROMPT_SHA256}, got {digest}"
        )
    text = source.decode("utf-8")
    for marker in ("[[INSIGHT]]", "[[BULLETS]]"):
        if marker not in text:
            raise ValueError(f"official prompt is missing placeholder {marker}")
    return text, origin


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


# --- verbatim ports from the upstream repo -------------------------------------

def bullet_processor(summary: str) -> list[str]:
    """populate_summaries.bullet_processor: split on newlines, strip, drop empty."""
    lines = summary.split("\n")
    return [ln.strip() for ln in lines if ln.strip() != ""]


def extract_citations(bullet: str) -> list[int]:
    """utils_eval.extract_citations: pull [d, d] style markers into ints."""
    matches = re.findall(r"\[([\d, ]+)\]", bullet)
    ref_ids: list[int] = []
    for match in matches:
        ref_ids += [int(m.strip()) for m in match.split(",") if len(m.strip()) > 0]
    return ref_ids


def build_bullets_str(bullets: list[str]) -> str:
    """populate_eval.evaluate_insights: json.dumps of numbered bullets, indent=1."""
    return json.dumps(
        {"bullets": [{"bullet_id": i + 1, "text": b} for i, b in enumerate(bullets)]},
        indent=1,
    )


def score_insight(
    coverage_label: str, bullet_id: Any, bullets: list[str], ref_citations: set[int]
) -> dict[str, Any]:
    """Port of the per-insight body of utils_eval.compute_single_sample_scores.

    Returns the five component scores plus whether the insight counted toward the
    citation pool (only covered insights do, matching the upstream code where
    citation_* lists are appended only inside the coverage branch).
    """
    cov_score = 0.0
    cit_score = cit_prec = cit_rec = 0.0
    counted_citation = False
    if coverage_label in ("PARTIAL_COVERAGE", "FULL_COVERAGE"):
        cov_score = 1.0 if coverage_label == "FULL_COVERAGE" else PARTIAL_SCORE
        idx = int(bullet_id)  # raises on non-int -> handled by caller as failure
        if idx < 1 or idx > len(bullets):
            raise ValueError(f"bullet_id {idx} out of range 1..{len(bullets)}")
        bullet_match = bullets[idx - 1]
        gen_citations = {c + CITE_OFFSET for c in extract_citations(bullet_match)}
        P = 0.0 if len(gen_citations) == 0 else len(gen_citations & ref_citations) / len(gen_citations)
        R = 0.0 if len(ref_citations) == 0 else len(gen_citations & ref_citations) / len(ref_citations)
        F1 = 0.0 if P + R == 0 else 2 * P * R / (P + R)
        cit_prec, cit_rec, cit_score = P, R, F1
        counted_citation = True
    return {
        "coverage_score": cov_score,
        "citation_score": cit_score,
        "citation_precision": cit_prec,
        "citation_recall": cit_rec,
        "joint_score": cov_score * cit_score,
        "counted_citation": counted_citation,
    }


# --- per-item judging ----------------------------------------------------------

class InsightJudge:
    def __init__(self, settings: dict[str, Any], prompt_template: str, secret: str, secrets: list[str]):
        self.settings = settings
        self.prompt_template = prompt_template
        self.secret = secret
        self.secrets = secrets
        self.request_count = 0
        # Judge-side token usage, summed across every per-insight coverage call
        # (the endpoint returns an OpenAI-compatible ``usage`` block per response).
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.usage_reported = 0
        self.lock = threading.Lock()

    def coverage_verdict(self, insight_text: str, bullets_str: str) -> tuple[str, Any]:
        populated = self.prompt_template.replace("[[BULLETS]]", bullets_str).replace(
            "[[INSIGHT]]", insight_text
        )
        # Upstream populate_eval.evaluate_insights sends a single user message and
        # nothing else; replicate that exactly (no system prompt).
        payload = {
            "model": self.settings["model"],
            "temperature": self.settings.get("temperature", 0.0),
            "top_p": self.settings.get("top_p", 1.0),
            "max_tokens": self.settings.get("max_tokens", 256),
            "messages": [{"role": "user", "content": populated}],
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

        result, attempts, error = se.retry_call(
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
        return result["content"], attempts


def parse_verdict(content: str) -> tuple[str, Any]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in judge output")
    obj = json.loads(match.group(0))
    coverage = obj.get("coverage")
    if coverage not in COVERAGE_LABELS:
        raise ValueError(f"invalid coverage label: {coverage!r}")
    return coverage, obj.get("bullet_id")


def judge_one(
    source: dict[str, Any], rollout: dict[str, Any], judge: InsightJudge
) -> dict[str, Any]:
    item_id = str(source["id"])
    candidate = rollout.get("candidate")
    if rollout.get("status") != "succeeded" or not isinstance(candidate, str) or not candidate.strip():
        return {"item_id": item_id, "status": "failed", "error": "source rollout failed"}

    meta = source.get("metadata", {})
    insights = meta.get("insights", [])
    ref_map_raw = meta.get("insight_ref_citations", {})
    if not insights:
        return {"item_id": item_id, "status": "failed", "error": "no gold insights in snapshot"}

    bullets = bullet_processor(candidate)
    bullets_str = build_bullets_str(bullets)

    insight_records: list[dict[str, Any]] = []
    try:
        for ins in insights:
            insight_id = ins["insight_id"]
            ref_citations = set(ref_map_raw.get(insight_id, []))
            content, _ = judge.coverage_verdict(ins["insight"], bullets_str)
            coverage_label, bullet_id = parse_verdict(content)
            comp = score_insight(coverage_label, bullet_id, bullets, ref_citations)
            insight_records.append({
                "insight_id": insight_id,
                "coverage": coverage_label,
                "bullet_id": bullet_id,
                **comp,
            })
    except Exception as exc:  # judge/network/parse failure on any insight
        return {
            "item_id": item_id, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "insights_scored": len(insight_records),
        }

    return {
        "item_id": item_id, "status": "succeeded",
        "domain": meta.get("domain"),
        "n_bullets": len(bullets),
        "n_insights": len(insight_records),
        "insights": insight_records,
        "metadata": {k: v for k, v in meta.items() if k != "insights"},
    }


def zero_record_summhay(source: dict[str, Any]) -> dict[str, Any]:
    """A failed item scored 0: one 0-score insight per gold insight so the
    per-insight coverage/joint pool denominator is unchanged. Citation P/R/F1
    pools over COVERED insights only (paper), so a 0-coverage insight is
    correctly excluded from those (counted_citation=False)."""
    meta = source.get("metadata", {})
    insights = meta.get("insights", [])
    recs = [{
        "insight_id": ins.get("insight_id"), "coverage": "NO_COVERAGE",
        "bullet_id": None, "coverage_score": 0.0, "joint_score": 0.0,
        "citation_score": 0.0, "citation_precision": 0.0,
        "citation_recall": 0.0, "counted_citation": False,
    } for ins in insights]
    return {
        "item_id": str(source["id"]), "status": "scored_zero",
        "n_insights": len(recs), "insights": recs,
    }


def pooled_means(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Flat-pool every per-insight score across items, then mean.

    Mirrors utils_eval.compute_2d_rag_results with skip_mean=True followed by
    np.mean: coverage/joint over all insights, citation P/R/F1 over covered only.
    """
    coverage, joint, citation, prec, rec = [], [], [], [], []
    for row in results:
        for ins in row["insights"]:
            coverage.append(ins["coverage_score"])
            joint.append(ins["joint_score"])
            if ins["counted_citation"]:
                citation.append(ins["citation_score"])
                prec.append(ins["citation_precision"])
                rec.append(ins["citation_recall"])

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "insights_total": len(coverage),
        "insights_covered": len(citation),
        "coverage_score": mean(coverage),
        "citation_score": mean(citation),
        "citation_precision": mean(prec),
        "citation_recall": mean(rec),
        "joint_score": mean(joint),
    }


def sum_rollout_usage(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the tested-API (candidate rollout) token usage.

    The generic self_eval.py rollout preserves each response's OpenAI-compatible
    ``usage`` block inside ``raw_response``; here we total it so the SummHay
    eval_record reports the tested-model consumption alongside the judge's.
    Absent when rollouts were assembled without ``raw_response`` (e.g. trimmed).
    """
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
    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    rollout_path = Path(args.rollouts).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    )

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != "SummHay" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("official SummHay runner requires enabled dataset_id='SummHay'")
    prompt_template, prompt_origin = load_official_prompt(args.official_prompts)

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

    # The rollout's run_manifest.json carries the candidate model + endpoint that
    # produced these rollouts (self_eval.public_endpoint keeps api_base). Read it
    # once so the usage block can attribute the tested-API consumption correctly;
    # the scorer's own config has no rollout override, hence no api_base.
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
        "run_type": "summhay_official_per_insight_judge_only", "dataset_id": dataset_id,
        "input": {"path": str(input_path), "sha256": se.sha256_file(input_path), "selected_count": len(sources)},
        "source_rollouts": {"path": str(rollout_path), "sha256": se.sha256_file(rollout_path)},
        "candidate_model": rollout_model,
        "judge": {
            **se.public_endpoint(judge_settings),
            "temperature": judge_settings.get("temperature", 0.0),
            "top_p": judge_settings.get("top_p", 1.0),
            "max_tokens": judge_settings.get("max_tokens", 256),
        },
        "metric": {
            "name": "SummHay", "implementation": "official per-insight coverage + citation-F1",
            "upstream_commit": UPSTREAM_COMMIT, "prompt_origin": prompt_origin,
            "prompt_sha256": EVAL_PROMPT_SHA256,
            "partial_score": PARTIAL_SCORE, "cite_offset": CITE_OFFSET,
            "aggregation": "flat-pool per-insight scores across all subtopics, then mean",
        },
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if output_dir is None:
        output_dir = se.default_output_dir(
            dataset_id, rollout_model or judge_settings.get("model")
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    se.write_json(output_dir / "run_manifest.json", manifest)
    _t_total0 = time.monotonic()
    judge = InsightJudge(judge_settings, prompt_template, secret, [secret])
    results: list[dict[str, Any]] = []
    _rmeta = {}
    _rmp = rollout_path.parent / "run_manifest.json"
    if _rmp.exists():
        _rmeta = json.loads(_rmp.read_text()).get("rollout", {})
    _progress = se.ProgressLog(
        Path(args.progress_file).expanduser() if getattr(args, "progress_file", None) else output_dir / "progress.log",
        args.progress_total if getattr(args, "progress_total", None) else len(sources),
        dataset_id, _rmeta.get("model"), _rmeta.get("api_base"),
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
    # D1: inject one 0-score insight per gold insight for each failed item so
    # the per-insight coverage/joint pool denominator = full selected set.
    failed_sources = [s for s in sources if str(s["id"]) not in {r["item_id"] for r in valid}]
    zeros = [zero_record_summhay(s) for s in failed_sources]
    pooled = pooled_means(valid + zeros)
    total_seconds = round(time.monotonic() - _t_total0, 3)
    _complete = len(valid) == len(sources)
    record = {
        "schema_version": "1.0",
        "status": "succeeded" if _complete else ("partial" if valid else "failed"),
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
        "coverage": len(valid) / len(sources) if sources else None,
        "judge_requests": judge.request_count,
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
        "metric_partial_score": PARTIAL_SCORE, "metric_cite_offset": CITE_OFFSET,
        **pooled,
    }
    manifest["status"] = record["status"]
    manifest["result"] = record
    se.write_json(output_dir / "eval_record.json", record)
    se.write_json(output_dir / "run_manifest.json", manifest)
    if _run_label is None:
        _progress.footer(record)
    print(json.dumps(record, ensure_ascii=False))
    return 0 if record["status"] == "succeeded" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

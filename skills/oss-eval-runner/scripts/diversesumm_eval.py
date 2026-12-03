#!/usr/bin/env python3
"""Score existing DiverseSumm rollouts with the official Coverage-Likert protocol.

DiverseSumm ("Embrace Divergence for Richer Insights", Salesforce, NAACL 2024,
arXiv:2309.09369, Apache-2.0) cannot be expressed by the generic single-call
judge protocol: the recommended metric grades each story's whole question/answer
set against the candidate summary with a dedicated Coverage-Likert prompt, and
the optional faithfulness metric fans out to one call per source article. This
dedicated script is the *scoring* half of a two-stage flow — the candidate
summaries are produced by the generic ``self_eval.py`` rollout (which writes
``rollouts.jsonl``); this script consumes that artifact plus the checksummed
prepared snapshot (which carries the gold ``question_answers``) and emits
``run_manifest.json`` / ``judgments.jsonl`` / ``eval_record.json``.

Protocol provenance (paper Table 5 ``protocol_correlation``, Kendall Tau):
  * Coverage = single-answer grading, QA-pairs reference, whole Summary, GPT-4,
    Likert 1-10 -> best coverage protocol (corr 36.75). ONE call per story.
  * Faithfulness (optional, ``--faithfulness``) = single-answer Likert, per
    source Article -> budget alternative (corr 21.18). TEN calls per story,
    averaged. (The best faithfulness protocol is both-way Pairwise, which needs
    a second competitor summary and is therefore not self-contained.)

The judge prompt templates are reproduced VERBATIM from the paper's arXiv figure
PDFs (``figures/coverage_likert.pdf`` / ``figures/faithfulness_likert.pdf``);
the released GitHub repo ships NO metric or judge code. See references for the
figure SHA-256 provenance and the two reconstruction points flagged below.

Dataset score = mean raw rating across all stories (paper Table 6
``size_coverage`` convention, coverage-Likert QA-pairs GPT-4, ~1-10 raw mean).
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


UPSTREAM_COMMIT = "42f22e34f3ad4a99072820eb0a3b0eb0697822ce"

# --- verbatim judge prompt templates (from the arXiv figure PDFs) --------------
# Recovered via pdfminer from the paper e-print; the released repo ships no judge
# code. The figure PDF SHA-256s (provenance, recorded in the run manifest):
COVERAGE_LIKERT_PDF_SHA256 = (
    "983227b170b8847f70df475d391fbb7a5063e33138cecc1d301215c550b3f880"
)
FAITHFULNESS_LIKERT_PDF_SHA256 = (
    "21e8897d9cadf4ae1d3f4d06423d5fb5707eed4b89b2c911c50626b45609e5c5"
)

# The PDF figures wrap prose to fit the figure box; the visual line-breaks inside
# a sentence are layout artifacts, joined here into continuous prose. Every token,
# the "scale of 1 to 10", the "[[rating]]" format and the [QAs]/[ARTICLE]/[SUMMARY]
# placeholders are verbatim. (RECONSTRUCTION POINT 1: sentence re-flow.)
COVERAGE_LIKERT_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the response "
    "provided by an AI assistant. Your evaluation should consider coverage of the "
    "summary with regard to the question and answers (i.e. how much information in "
    "the question and answers is covered by the summary). Begin your evaluation by "
    "providing a short explanation. Be as objective as possible. After providing "
    "your explanation, please rate the response on a scale of 1 to 10 by strictly "
    'following this format: "[[rating]]", for example: "Rating: [[5]]". "[[1]]" '
    'indicates lowest coverage, whereas "[[10]]" indicates highest coverage.\n\n'
    "[Questions and Answers]\n[QAs]\n\n"
    "[The Start of Assistant Answer]\n[SUMMARY]\n[The End of Assistant  Answer]"
)
FAITHFULNESS_LIKERT_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the response "
    "provided by an AI assistant. Your evaluation should consider faithfulness of "
    "the summary with regard to the given article (i.e. whether the summary is "
    "factually consistent with the article). Begin your evaluation by providing a "
    "short explanation. Be as objective as possible. After providing your "
    "explanation, please rate the response on a scale of 1 to 10 by strictly "
    'following this format: "[[rating]]", for example: "Rating: [[5]]". "[[1]]" '
    'indicates lowest faithfulness, whereas "[[10]]" indicates highest '
    "faithfulness.\n\n"
    "[Article]\n[ARTICLE]\n\n"
    "[The Start of Assistant Answer]\n[SUMMARY]\n[The End of Assistant  Answer]"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="DiverseSumm dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", help="New output directory; defaults to ./self-eval_results/eval_report/<bench>/<model>-<bench>-<date>-v<N>")
    parser.add_argument("--secrets-config", help="Named API-key JSON")
    parser.add_argument(
        "--faithfulness", action="store_true",
        help="Also run the per-article Faithfulness-Likert metric (10x judge calls)",
    )
    parser.add_argument("--limit", type=int, help="Judge only the first N selected rows")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent stories")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter; defaults to selected item count")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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


# --- reconstruction helpers (flagged; repo ships no eval code) -----------------

def serialize_qas(question_answers: list[dict[str, Any]]) -> str:
    """Serialize a story's question_answers into the [QAs] block.

    RECONSTRUCTION POINT 2: the paper's figure shows only the ``[QAs]``
    placeholder, not its serialization. Each question is followed by the flat
    list of every answer across its answer_groups (the "question and answers"
    the Coverage-Likert prompt refers to). Conservative, deterministic.
    """
    parts: list[str] = []
    for idx, qa in enumerate(question_answers, 1):
        parts.append(f"Question {idx}: {qa['question']}")
        parts.append("Answers:")
        for group in qa.get("answer_groups", []):
            for answer in group:
                text = answer.get("answer", "").strip()
                if text:
                    parts.append(f"- {text}")
        parts.append("")
    return "\n".join(parts).strip()


_SUMMARY_RE = re.compile(r"```?\s*Summary:\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_summary(candidate: str) -> str:
    """Pull the summary body out of the official ```Summary: [...]``` wrapper.

    The official prompt instructs the model to answer as ```Summary: [text]```.
    If the wrapper is present the inner text is used; otherwise the whole
    candidate is graded (a non-conforming candidate is scored as-is, since
    format-following is part of the measured behavior). RECONSTRUCTION POINT 3.
    """
    match = _SUMMARY_RE.search(candidate)
    if match and match.group(1).strip():
        return match.group(1).strip()
    stripped = candidate.strip()
    # tolerate a bare "Summary:" prefix without code fences
    bare = re.match(r"(?is)^summary:\s*(.+)$", stripped)
    if bare and bare.group(1).strip():
        return bare.group(1).strip()
    return stripped


def parse_rating(content: str, low: int = 1, high: int = 10) -> int:
    """Extract the [[rating]] integer, taking the last such marker."""
    matches = re.findall(r"\[\[\s*(\d+)\s*\]\]", content)
    if not matches:
        raise ValueError("no [[rating]] marker in judge output")
    value = int(matches[-1])
    if value < low or value > high:
        raise ValueError(f"rating {value} out of range {low}..{high}")
    return value


# --- per-story judging ---------------------------------------------------------

class LikertJudge:
    def __init__(self, settings: dict[str, Any], secret: str, secrets: list[str]):
        self.settings = settings
        self.secret = secret
        self.secrets = secrets
        self.request_count = 0
        # Judge-side token usage, summed across every judge call (OpenAI-compatible
        # returns an OpenAI-compatible ``usage`` block per response).
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.usage_reported = 0
        self.lock = threading.Lock()

    def rate(self, populated_prompt: str) -> str:
        # The paper's judge is a single-message chat with no system prompt.
        payload = {
            "model": self.settings["model"],
            "temperature": self.settings.get("temperature", 0.0),
            "top_p": self.settings.get("top_p", 1.0),
            "max_tokens": self.settings.get("max_tokens", 512),
            "messages": [{"role": "user", "content": populated_prompt}],
        }
        with self.lock:
            self.request_count += 1

        def request_and_parse() -> dict[str, Any]:
            response = se.http_json(
                se.chat_url(self.settings["api_base"]), method="POST",
                payload=payload, secret=self.secret,
                timeout=self.settings["timeout_seconds"],
            )
            return {"content": se.extract_content(response), "usage": response.get("usage")}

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
        return result["content"]


def judge_one(
    source: dict[str, Any],
    rollout: dict[str, Any],
    judge: LikertJudge,
    do_faithfulness: bool,
) -> dict[str, Any]:
    item_id = str(source["id"])
    candidate = rollout.get("candidate")
    if rollout.get("status") != "succeeded" or not isinstance(candidate, str) or not candidate.strip():
        return {"item_id": item_id, "status": "failed", "error": "source rollout failed"}

    meta = source.get("metadata", {})
    question_answers = meta.get("question_answers", [])
    if not question_answers:
        return {"item_id": item_id, "status": "failed", "error": "no question_answers in snapshot"}

    summary = extract_summary(candidate)
    try:
        qas_block = serialize_qas(question_answers)
        cov_prompt = COVERAGE_LIKERT_PROMPT.replace("[QAs]", qas_block).replace(
            "[SUMMARY]", summary
        )
        cov_content = judge.rate(cov_prompt)
        coverage_rating = parse_rating(cov_content)

        record: dict[str, Any] = {
            "item_id": item_id,
            "status": "succeeded",
            "n_articles": meta.get("n_articles"),
            "n_questions": len(question_answers),
            "coverage_rating": coverage_rating,
        }

        if do_faithfulness:
            # Faithfulness needs the source article texts. They are reconstructed
            # from the rollout's own request messages (the official prompt embeds
            # all 10 articles verbatim), avoiding a second dependency on raw data.
            faith_ratings = _faithfulness_ratings(rollout, summary, judge)
            record["faithfulness_ratings"] = faith_ratings
            record["faithfulness_rating"] = (
                sum(faith_ratings) / len(faith_ratings) if faith_ratings else None
            )
        return record
    except Exception as exc:  # judge/network/parse failure
        return {
            "item_id": item_id, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }


_ARTICLE_SPLIT_RE = re.compile(r"Article \d+ \n ==== \n")


def _extract_articles_from_messages(messages: list[dict[str, str]]) -> list[str]:
    """Recover the per-article texts from the official user prompt.

    The official long-context prompt renders articles as
    ``Article {idx} \\n ==== \\n{content}\\n`` inside the user message between the
    two ``==========`` fences. This split mirrors that layout. Used only for the
    optional faithfulness metric.
    """
    user = next((m["content"] for m in messages if m.get("role") == "user"), "")
    fence = "=========="
    first = user.find(fence)
    second = user.find(fence, first + len(fence)) if first != -1 else -1
    body = user[first + len(fence): second] if first != -1 and second != -1 else user
    chunks = _ARTICLE_SPLIT_RE.split(body)
    return [c.strip() for c in chunks if c.strip()]


def _faithfulness_ratings(rollout: dict[str, Any], summary: str, judge: LikertJudge) -> list[int]:
    # self_eval.py rollout rows carry the sent messages under request.messages.
    messages = (rollout.get("request") or {}).get("messages") or rollout.get("messages") or []
    articles = _extract_articles_from_messages(messages)
    if not articles:
        raise ValueError("could not recover source articles for faithfulness")
    ratings: list[int] = []
    for article in articles:
        prompt = FAITHFULNESS_LIKERT_PROMPT.replace("[ARTICLE]", article).replace(
            "[SUMMARY]", summary
        )
        content = judge.rate(prompt)
        ratings.append(parse_rating(content))
    return ratings


def sum_rollout_usage(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the tested-API (candidate rollout) token usage.

    The generic self_eval.py rollout preserves each response's OpenAI-compatible
    ``usage`` block inside ``raw_response``; total it so the eval_record reports
    the tested-model consumption alongside the judge's. Absent when rollouts were
    assembled without ``raw_response`` (e.g. trimmed).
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
        "requests": len(rollouts),
        "requests_with_usage": reported,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def zero_record_diversesumm(source: dict[str, Any], do_faithfulness: bool) -> dict[str, Any]:
    """A failed item scored 0 (统一记0): coverage/faithfulness rating = 0.
    Marked status=="scored_zero" so it feeds the mean denominator but is NOT
    double-counted as a succeeded item in reporting."""
    rec = {"item_id": str(source["id"]), "status": "scored_zero", "coverage_rating": 0.0}
    if do_faithfulness:
        rec["faithfulness_rating"] = 0.0
    return rec


def aggregate(results: list[dict[str, Any]], do_faithfulness: bool) -> dict[str, Any]:
    # D1: denominator = every scored item (succeeded + scored_zero failures).
    scored = [r for r in results if r["status"] in ("succeeded", "scored_zero")]
    coverage = [r["coverage_rating"] for r in scored]

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    agg: dict[str, Any] = {
        "coverage_rating_mean": mean(coverage),
        "coverage_scale": "1-10",
    }
    if do_faithfulness:
        faith = [
            r["faithfulness_rating"] for r in scored
            if r.get("faithfulness_rating") is not None
        ]
        agg["faithfulness_rating_mean"] = mean(faith)
        agg["faithfulness_scale"] = "1-10"
    return agg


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
    if dataset_id != "DiverseSumm" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("official DiverseSumm runner requires enabled dataset_id='DiverseSumm'")

    for marker in ("[QAs]", "[SUMMARY]"):
        if marker not in COVERAGE_LIKERT_PROMPT:
            raise ValueError(f"coverage prompt missing placeholder {marker}")
    if args.faithfulness:
        for marker in ("[ARTICLE]", "[SUMMARY]"):
            if marker not in FAITHFULNESS_LIKERT_PROMPT:
                raise ValueError(f"faithfulness prompt missing placeholder {marker}")

    sources = read_jsonl(input_path, config["fields"]["id"])
    rollouts = read_jsonl(rollout_path, "item_id")
    rollout_by_id = {str(row["item_id"]): row for row in rollouts}

    # A judge-only stage scores exactly what the rollout produced: restrict the
    # snapshot to the rollout's item ids (which are the framework's deterministic
    # sample), preserving snapshot order. This keeps scoring aligned with any
    # sampling.max_samples used at rollout time without re-deriving the sample.
    sources = [row for row in sources if str(row["id"]) in rollout_by_id]
    if not sources:
        raise ValueError("no snapshot rows match the rollout item ids")
    if args.limit is not None:
        sources = sources[: args.limit]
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

    manifest = {
        "schema_version": "1.0", "created_at": se.utc_now(),
        "status": "planned" if args.dry_run else "running",
        "run_type": "diversesumm_official_coverage_likert_judge_only",
        "dataset_id": dataset_id,
        "input": {"path": str(input_path), "sha256": se.sha256_file(input_path), "selected_count": len(sources)},
        "source_rollouts": {"path": str(rollout_path), "sha256": se.sha256_file(rollout_path)},
        "candidate_model": json.loads(
            (rollout_path.parent / "run_manifest.json").read_text()
        ).get("rollout", {}).get("model") if (rollout_path.parent / "run_manifest.json").exists() else None,
        "judge": {
            **se.public_endpoint(judge_settings),
            "temperature": judge_settings.get("temperature", 0.0),
            "top_p": judge_settings.get("top_p", 1.0),
            "max_tokens": judge_settings.get("max_tokens", 512),
        },
        "metric": {
            "name": "DiverseSumm",
            "implementation": "official Coverage-Likert (QA-pairs, GPT judge, 1-10)",
            "faithfulness_enabled": bool(args.faithfulness),
            "upstream_commit": UPSTREAM_COMMIT,
            "coverage_prompt_pdf_sha256": COVERAGE_LIKERT_PDF_SHA256,
            "faithfulness_prompt_pdf_sha256": FAITHFULNESS_LIKERT_PDF_SHA256,
            "aggregation": "mean raw rating across stories (paper Table 6 convention)",
        },
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    _rmeta = {}
    _rmp = rollout_path.parent / "run_manifest.json"
    if _rmp.exists():
        _rmeta = json.loads(_rmp.read_text()).get("rollout", {})
    rollout_model = _rmeta.get("model")
    rollout_endpoint = _rmeta.get("api_base")

    if output_dir is None:
        output_dir = se.default_output_dir(
            dataset_id, rollout_model or judge_settings.get("model")
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    se.write_json(output_dir / "run_manifest.json", manifest)
    _t_total0 = time.monotonic()
    judge = LikertJudge(judge_settings, secret, [secret])
    results: list[dict[str, Any]] = []
    _progress = se.ProgressLog(
        Path(args.progress_file).expanduser() if getattr(args, "progress_file", None) else output_dir / "progress.log",
        args.progress_total if getattr(args, "progress_total", None) else len(sources),
        dataset_id, rollout_model, rollout_endpoint,
        judge_settings.get("model"), se.endpoint_host(judge_settings["api_base"]),
    )
    _run_label = getattr(args, "run_label", None)
    _t_judge0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                judge_one, source, rollout_by_id[str(source["id"])], judge, args.faithfulness
            ): str(source["id"])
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
    # D1: score the full selected set — failed items contribute 0 so the
    # rating means have a constant denominator (= len(sources)).
    failed_sources = [s for s in sources if str(s["id"]) not in {r["item_id"] for r in valid}]
    zeros = [zero_record_diversesumm(s, args.faithfulness) for s in failed_sources]
    agg = aggregate(valid + zeros, args.faithfulness)
    total_seconds = round(time.monotonic() - _t_total0, 3)
    complete = len(valid) == len(sources)
    failed_ids = [str(r.get("item_id")) for r in results if r.get("status") != "succeeded"]
    if complete:
        status = "succeeded"
        note = None
    elif valid:
        status = "partial"
        note = f"\u975e\u5b8c\u6574\u5bf9\u699c\u5206\uff1a{len(failed_ids)}/{len(sources)} \u6761\u5931\u8d25\uff0c\u5206\u6570\u57fa\u4e8e {len(valid)} \u6761\u6210\u529f\u6837\u672c"
    else:
        status = "failed"
        note = "\u5168\u90e8\u5931\u8d25"
    # Attribute tested-API usage to exactly the rollouts that were scored.
    scored_rollouts = [rollout_by_id[str(s["id"])] for s in sources]
    record = {
        "schema_version": "1.0",
        "status": status,
        "dataset_id": dataset_id, "selected_items": len(sources),
        "successful_items": len(valid), "failed_items": len(sources) - len(valid),
        "failed_count": len(sources) - len(valid),
        "truncated_count": sum(1 for row in scored_rollouts if row.get("truncated")),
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
                **sum_rollout_usage(scored_rollouts),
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
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

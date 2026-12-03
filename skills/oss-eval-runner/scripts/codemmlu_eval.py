#!/usr/bin/env python3
"""Score a CodeMMLU rollout run (100%% rule-based, NO LLM judge).

CodeMMLU (arXiv:2410.01999, ICLR 2025) is multiple-choice: extract the chosen
option letter from the candidate reply and compare it to the golden letter.
There is no judge endpoint anywhere, so the generic single-call judge protocol
cannot express it and CodeMMLU uses this dedicated scorer (like
``jsonschemabench_eval.py`` / ``lifbench_eval.py``).

Headline metric = **micro-average accuracy over all selected rows** (correct /
selected). Verified against the official leaderboard: reconstructing three
models' ``results.json`` rows from the paper's Table 9 per-subset scores
weighted by the HF row counts reproduces ``pass@1.complete`` /
``syntactic_accuracy`` / ``semantic_accuracy`` / ``realtask_accuracy`` to within
0.03pp, while a 9-subset macro average is off by ~10pp. See
``references/codemmlu.md`` §3.

Extraction pipeline [user decision 2026-10-09]: the official lowercasing
transformation WITHOUT its base-model stop-token truncation, then the official
three-tier regex. Upstream ships ``process_response`` and ``parse_answer`` but
wires neither (both backends carry ``# TODO: process response and extract
answer``; ``evaluator.acc_evaluate()`` is ``pass``), so no official calling
convention exists. Measured on 108 cached gpt-4o replies: strict 64.8%,
upstream-as-is 62.0% (20 replies truncated at markdown ``###`` headers, losing
the answer), lowercase-without-truncation 75.9% and best in 8 of 9 subsets. All
three conventions are recorded per row so a run can be re-cut without a
re-rollout. See ``references/codemmlu.md`` §4.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402

DATASET_ID = "CodeMMLU"

# Canonical subset order and leaderboard category grouping (prepare_codemmlu.py
# writes both onto every row; re-derived here from metadata).
SUBSET_ORDER = (
    "api_frameworks",
    "programming_syntax",
    "software_principles",
    "dbms_sql",
    "others",
    "code_completion",
    "fill_in_the_middle",
    "code_repair",
    "execution_prediction",
)
CATEGORIES = ("syntactic", "semantic", "fundamental")


# ---------------------------------------------------------------------------
# Official answer extraction. parse_answer and process_response are vendored
# VERBATIM from upstream src/codemmlu/task_utils.py at tree sha 2999a6a8887;
# process_response_nostop is that same transformation minus the stop-token
# truncation step (the scored pipeline — see module docstring).
#
# Behavioural notes on parse_answer (all upstream, all intentional, do NOT
# "improve" them or the run de-aligns from the leaderboard):
#   - tiers 1-2 use IGNORECASE and do NOT upper() the result, so they can return
#     a lowercase letter; we normalise only at comparison time.
#   - tier 3 is uppercase-only and takes the FIRST match anywhere in the text.
#   - upstream's `if len(match) > 1: return None` is commented out, so
#     multi-letter replies are NOT voided.
#   - the range is only A-E, so a golden F/G is unreachable (references §8).
# ---------------------------------------------------------------------------

# task_utils.py :: CodeMMLU.__init__ (self.stop_words)
STOP_WORDS = ["\n\nQ:", "\n\nQuestion:", "\n\n###", "\n#", "\n</", "\n```"]


def _stop_at_stop_token(decoded_string: str, stop_tokens: list[str]) -> str:
    """Verbatim from upstream task_utils.py::CodeMMLU._stop_at_stop_token."""
    min_stop_index = len(decoded_string)
    for stop_token in stop_tokens:
        stop_index = decoded_string.find(stop_token)
        if stop_index != -1 and stop_index < min_stop_index:
            min_stop_index = stop_index
    return decoded_string[:min_stop_index]


def _lowercase_tokens(answer: str) -> str:
    """The shared tail of both preprocessors (upstream, verbatim)."""
    answer = re.sub(r"[^A-Za-z0-9 \n]", "", answer)
    new_answer = []
    for item in answer.splitlines():
        for subitem in item.split(" "):
            if len(subitem) != 1:
                new_answer.append(subitem.lower())
            else:
                new_answer.append(subitem)
    new_answer = " ".join(new_answer)
    return re.sub(r"\s+", " ", new_answer).strip()


def process_response(example: str) -> str:
    """Verbatim from upstream task_utils.py::CodeMMLU.process_response."""
    return _lowercase_tokens(_stop_at_stop_token(example, STOP_WORDS))


def process_response_nostop(example: str) -> str:
    """process_response WITHOUT the stop-token truncation. THE SCORED path.

    The lowercasing is what matters: it stops "**A**nswer:" from shadowing a real
    "(C)" marker under the uppercase-only third regex tier, and likewise stops
    "Compile Error" from reading as a vote for C. The truncation step is the
    opposite — its stop words were chosen for base-model completion (where the
    model runs on into the next question), but chat models use markdown headers
    constantly, so it discards the answer on ~1 in 5 replies.
    """
    return _lowercase_tokens(example)


def parse_answer(example: str) -> str | None:
    """Verbatim from upstream task_utils.py::CodeMMLU.parse_answer."""
    extract = re.search(r"answer is (\(*[A-E][\).]*)", example, flags=re.IGNORECASE)
    if extract:
        return extract.group(1).replace("(", "").replace(")", "").replace(".", "").strip()

    extract = re.search(r"(\(*[A-E][\).]*) is correct", example, flags=re.IGNORECASE)
    if extract:
        return extract.group(1).replace("(", "").replace(")", "").replace(".", "").strip()

    match = re.findall(r"(A|B|C|D|E)", example)

    if match:
        return list(match)[0]  # Take the first one
    return None


# Explicit answer-declaration patterns, tried against the RAW reply (before any
# lowercasing, so \boxed{} survives). The LAST match in the text wins: reasoning
# models enumerate the options first and declare their choice at the end.
#
# Letters are restricted to A-E to match the official extractor's range: this
# patch changes WHERE the letter is read, not WHICH letters are legal.
_DECLARATION_PATTERNS = [
    # \boxed{B} / \boxed{(B)} — destroyed by the official lowercasing step
    re.compile(r"\\boxed\s*\{\s*\(?\s*([A-Ea-e])\s*\)?\s*\}"),
    # "the correct answer is (D)" / "correct option is D"
    re.compile(
        r"correct\s+(?:answer|option|choice|solution)\s+is\s*:?\s*\**\s*\(?\s*([A-Ea-e])\s*\)?",
        re.IGNORECASE,
    ),
    # "the answer is (D)" / "answer is D"
    re.compile(r"answer\s+is\s*:?\s*\**\s*\(?\s*([A-Ea-e])\s*\)?", re.IGNORECASE),
    # "Answer: (D)" / "**Answer:** D" / "Answer - D" / "Answer:**(D)**"
    re.compile(
        # "Answer: D" / "**Answer:** **(D)**" / "**Answer**: (D)" / "Answer - D"
        r"\banswers?[*\s]*[:\-\u2013\u2014][*\s]*\(?\s*([A-Ea-e])\s*\)?",
        re.IGNORECASE,
    ),
    # "option (D) is correct" / "(D) is the correct answer"
    re.compile(
        r"\(?\s*([A-Ea-e])\s*\)?\s*\**\s+is\s+(?:the\s+)?correct", re.IGNORECASE
    ),
    # "Therefore, option (D)." / "so the answer: option D" -- a trailing
    # "option X" near the end of the reply
    re.compile(r"\boption\s*\**\s*\(?\s*([A-Ea-e])\s*\)?\**\s*[.!]?\s*$", re.IGNORECASE),
]


def parse_declaration(example: str) -> str | None:
    """Return the letter from the LAST explicit answer declaration, or None.

    Runs on the raw reply so ``\\boxed{}`` is still intact. Among all patterns,
    the match that occurs latest in the text wins — a reply that analyses
    "(A) ... (B) ..." and then declares "Answer: (D)" resolves to D.
    """
    if not example:
        return None
    best_pos = -1
    best_letter: str | None = None
    for pattern in _DECLARATION_PATTERNS:
        for m in pattern.finditer(example):
            # end position: later declaration wins
            if m.end() > best_pos:
                best_pos = m.end()
                best_letter = m.group(1)
    return best_letter.upper() if best_letter else None


def extract_variants(reply: str, golden: str) -> dict[str, dict[str, Any]]:
    """Run all three conventions; only ``scored`` feeds the headline metric."""
    raw = reply or ""

    def hit(letter: str | None) -> bool:
        return letter is not None and letter.upper() == golden.upper()

    # `declaration` is the SCORED path (2026-10-12): last explicit declaration,
    # falling back to the official three tiers when the reply never declares.
    declaration = parse_declaration(raw) or parse_answer(process_response_nostop(raw))

    out: dict[str, dict[str, Any]] = {}
    for name, letter in (
        ("declaration", declaration),
        # previous scored path, kept so earlier numbers stay reproducible
        ("nostop", parse_answer(process_response_nostop(raw))),
        ("strict", parse_answer(raw)),
        ("official", parse_answer(process_response(raw))),
    ):
        out[name] = {"extracted": letter, "passed": hit(letter)}
    return out


def score_one(source: dict[str, Any], rollout: dict[str, Any]) -> dict[str, Any]:
    """Score one item. Returns a judgment row (status succeeded|failed).

    ``source`` is a row as normalised by ``se.load_rows``, so its id lives in
    ``item_id`` (not ``id``) and the prepared row's own metadata is under
    ``metadata``.
    """
    item_id = str(source["item_id"])
    metadata = source.get("metadata") or {}
    subset = metadata.get("subset")
    category = metadata.get("category")
    golden = str(metadata.get("answer") or source.get("reference") or "")

    base = {"item_id": item_id, "subset": subset, "category": category, "golden": golden}

    if rollout.get("status") != "succeeded":
        return {
            **base,
            "status": "failed",
            "error": "source rollout failed",
            "passed": False,
        }

    # se.run_rollout stores the model reply under "candidate".
    reply = rollout.get("candidate")
    if not isinstance(reply, str) or not reply.strip():
        return {
            **base,
            "status": "failed",
            "error": "empty candidate response",
            "passed": False,
        }

    variants = extract_variants(reply, golden)
    scored = variants["declaration"]
    return {
        **base,
        "status": "succeeded",
        "extracted": scored["extracted"],
        "passed": scored["passed"],
        # Official policy: an unparsable reply is "unanswered" -> wrong, but it
        # IS a successful scoring event (paper §4.1).
        "unparsable": scored["extracted"] is None,
        "variants": variants,
        "truncated": bool(rollout.get("truncated")),
        "golden_out_of_range": bool(metadata.get("golden_out_of_range")),
        "golden_beyond_regex": bool(metadata.get("golden_beyond_regex")),
    }


def read_jsonl(path: Path, id_field: str) -> list[dict[str, Any]]:
    """Read a JSONL file, requiring a unique non-empty value in ``id_field``.

    Local helper (the other dedicated scorers define their own; ``self_eval``
    exports ``write_jsonl`` but no reader).
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}: line {line_number} is not an object")
            key = str(row.get(id_field, ""))
            if not key:
                raise ValueError(f"{path}: line {line_number} has no {id_field!r}")
            if key in seen:
                raise ValueError(f"{path}: duplicate {id_field} {key!r}")
            seen.add(key)
            rows.append(row)
    return rows


def _frac(numerator: int, denominator: int) -> float | None:
    """Score as a 0..1 FRACTION.

    Framework convention: every bench stores scores as fractions (LIFBench
    ars_overall 0.7612, JSONSchemaBench empirical_coverage 0.9012, ...) because
    the footer's ``_fmt_pct`` multiplies by 100. Storing a percentage here makes
    the footer print "7444.44%".
    """
    if not denominator:
        return None
    return round(numerator / denominator, 6)


def _append_subset_block(progress_path: Path, record: dict[str, Any]) -> None:
    """Append a per-subset accuracy block after the shared RESULT footer.

    The shared renderer only formats scalar score keys, so the per-subset table
    is written here. Bench-local and additive: no other bench is affected.
    """
    by_subset = record.get("accuracy_by_subset") or {}
    if not by_subset:
        return
    lines = ["# ---- per-subset accuracy ----"]
    width = max(len(s) for s in by_subset)
    for subset, entry in by_subset.items():
        acc = entry.get("accuracy")
        shown = "-" if acc is None else f"{acc * 100:6.2f}%"
        lines.append(
            f"#   {subset:<{width}}  {shown}   "
            f"({entry.get('correct')}/{entry.get('total')})"
        )
    by_cat = record.get("accuracy_by_category") or {}
    if len(by_cat) > 1:
        lines.append("# ---- per-category accuracy ----")
        cwidth = max(len(c) for c in by_cat)
        for cat, entry in by_cat.items():
            acc = entry.get("accuracy")
            shown = "-" if acc is None else f"{acc * 100:6.2f}%"
            lines.append(
                f"#   {cat:<{cwidth}}  {shown}   "
                f"({entry.get('correct')}/{entry.get('total')})"
            )
    with progress_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="CodeMMLU dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", help="New output directory; defaults to the §4.6 fallback path")
    parser.add_argument("--limit", type=int, help="Score only the first N selected rows")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()

    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != DATASET_ID or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError(f"CodeMMLU scorer requires enabled dataset_id='{DATASET_ID}'")
    if not input_path.is_file():
        raise ValueError(f"input is not a file: {input_path}")

    rows = se.load_rows(
        input_path,
        config["fields"],
        metadata_fields=config["metadata_fields"],
        metadata_optional_fields=config["metadata_optional_fields"],
    )
    selected = se.select_rows(rows, config["sampling"]["max_samples"], config["sampling"]["seed"])
    if args.limit is not None:
        selected = selected[: args.limit]

    rollout_path = Path(args.rollouts).expanduser().resolve()
    if not rollout_path.is_file():
        raise ValueError(f"rollouts is not a file: {rollout_path}")
    rollouts = read_jsonl(rollout_path, "item_id")
    rollout_by_id = {str(row["item_id"]): row for row in rollouts}

    if args.dry_run:
        print(json.dumps({
            "status": "planned", "dataset_id": dataset_id,
            "selected_items": len(selected), "rollouts": len(rollout_by_id),
            "scoring": "rule-based (official letter extraction), judge_requests=0",
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    # Candidate model/endpoint come from the rollout's run_manifest.json: this
    # scorer's config has no rollout override, so reading it directly would
    # yield null (the SummHay pitfall).
    rollout_manifest_path = rollout_path.parent / "run_manifest.json"
    rollout_manifest: dict[str, Any] = {}
    if rollout_manifest_path.is_file():
        rollout_manifest = json.loads(rollout_manifest_path.read_text(encoding="utf-8"))
    rollout_meta = rollout_manifest.get("rollout") or {}
    rollout_model = rollout_meta.get("model")

    output_dir = (
        Path(args.output_dir).expanduser().resolve() if args.output_dir
        else se.default_output_dir(dataset_id, rollout_model or "codemmlu")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    progress_path = Path(args.progress_file) if args.progress_file else output_dir / "progress.log"
    progress = se.ProgressLog(
        progress_path,
        args.progress_total or len(selected),
        dataset_id,
        rollout_model,
        rollout_meta.get("host") or rollout_meta.get("api_base"),
        "rule-based (official letter extraction)",
        "local",
    )

    judge_started = time.monotonic()
    judgments: list[dict[str, Any]] = []
    for source in selected:
        item_id = str(source["item_id"])
        t0 = time.monotonic()
        rollout = rollout_by_id.get(item_id, {"status": "missing"})
        result = score_one(source, rollout)
        judgments.append(result)
        progress.item_done(
            "judge", item_id, result.get("status") == "succeeded",
            round(time.monotonic() - t0, 3), args.run_label,
        )
    judge_seconds = round(time.monotonic() - judge_started, 3)

    se.write_jsonl(output_dir / "judgments.jsonl", judgments)

    # ---- aggregate ---------------------------------------------------------
    total = len(selected)
    succeeded = [j for j in judgments if j["status"] == "succeeded"]
    failed = [j for j in judgments if j["status"] != "succeeded"]
    correct = sum(1 for j in succeeded if j["passed"])
    unparsable = sum(1 for j in succeeded if j.get("unparsable"))
    truncated_count = sum(1 for j in judgments if j.get("truncated"))

    coverage = round(len(succeeded) / total, 6) if total else 0.0
    status = "succeeded" if coverage >= 1.0 else ("partial" if coverage > 0 else "failed")

    # Denominator is ALWAYS the selected total: failed rows count as 0.
    accuracy = _frac(correct, total)

    def bucket(key: str, order: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name in order:
            members = [j for j in judgments if j.get(key) == name]
            if not members:
                continue
            ok = sum(1 for j in members if j["status"] == "succeeded" and j["passed"])
            out[name] = {
                "total": len(members),
                "scored": sum(1 for j in members if j["status"] == "succeeded"),
                "correct": ok,
                "accuracy": _frac(ok, len(members)),
            }
        return out

    subset_breakdown = bucket("subset", SUBSET_ORDER)
    category_breakdown = bucket("category", CATEGORIES)

    variant_stats: dict[str, dict[str, Any]] = {}
    for name, pipeline in (
        ("declaration",
         "SCORED: last explicit declaration (incl. \\boxed{}), falling back to "
         "process_response_nostop + parse_answer"),
        ("nostop", "process_response_nostop + parse_answer (previous scored path)"),
        ("strict", "parse_answer(raw)"),
        ("official", "process_response + parse_answer (upstream funcs as-is)"),
    ):
        hits = sum(1 for j in succeeded if (j.get("variants") or {}).get(name, {}).get("passed"))
        none_letters = sum(
            1 for j in succeeded
            if (j.get("variants") or {}).get(name, {}).get("extracted") is None
        )
        variant_stats[name] = {
            "pipeline": pipeline,
            "accuracy": _frac(hits, total),
            "no_letter": none_letters,
        }

    # Unweighted mean of the per-subset fractions (reference only — the
    # leaderboard is micro, see module docstring).
    macro_subset = (
        round(
            sum(e["accuracy"] for e in subset_breakdown.values() if e["accuracy"] is not None)
            / len(subset_breakdown),
            6,
        )
        if subset_breakdown else None
    )

    record: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_id": dataset_id,
        "status": status,
        "coverage": coverage,
        "selected_items": total,
        "successful_items": len(succeeded),
        "correct_items": correct,
        "metric_name": "accuracy",
        # Headline, leaderboard-comparable metric (micro over all rows).
        "accuracy": accuracy,
        # The leaderboard's three category columns.
        "syntactic_accuracy": category_breakdown.get("syntactic", {}).get("accuracy"),
        "semantic_accuracy": category_breakdown.get("semantic", {}).get("accuracy"),
        "fundamental_accuracy": category_breakdown.get("fundamental", {}).get("accuracy"),
        # Unweighted 9-subset macro, for reference only — leaderboard is micro.
        "macro_subset_accuracy": macro_subset,
        "unparsable_count": unparsable,
        "accuracy_by_subset": subset_breakdown,
        "accuracy_by_category": category_breakdown,
        # Diagnostics: the other two extraction conventions, so a run can be
        # re-cut without a re-rollout. NOT the scored metric.
        "extraction_variants": variant_stats,
        "failed_count": len(failed),
        "failed_item_ids": [j["item_id"] for j in failed],
        "rollout_failures": len(failed),
        "judge_failures": 0,
        "failure_reasons": se._tally_failure_reasons(judgments),
        "truncated_count": truncated_count,
        "timing": {
            # This entry point only scores; the rollout span belongs to the
            # orchestrator, which overwrites rollout_seconds/total_seconds.
            "rollout_seconds": None,
            "judge_seconds": judge_seconds,
            "total_seconds": round(time.monotonic() - started, 3),
        },
        "usage": {
            "tested_api": {
                **se.sum_api_usage(rollouts),
                "model": rollout_model,
                "endpoint": rollout_meta.get("endpoint") or rollout_meta.get("api_base"),
            },
            # Rule-based scoring makes zero judge calls; null is correct here and
            # must not be padded with a fake block.
            "judge": None,
        },
        "scoring": {
            "method": (
                "rule-based: the LAST explicit answer declaration in the reply "
                "(incl. \\boxed{}, read before any lowercasing), falling back to "
                "the official lowercasing-without-truncation + three-tier regex "
                "when the reply never declares an option"
            ),
            "source": "FSoft-AI4Code/CodeMMLU@2999a6a src/codemmlu/task_utils.py",
            "pipeline_decision": (
                "upstream wires neither function (backends carry a TODO, "
                "acc_evaluate is pass), so the calling convention is ours. "
                "2026-10-12: switched the scored path to last-declaration after "
                "the official first-A-E-anywhere tier was shown to score "
                "reasoning models on the leading option of their own analysis "
                "(qwen3.5-35b-a3b: 72.4% of rows extracted as 'A', per-golden "
                "accuracy 0.827/0.197/0.211/0.220). All four conventions are "
                "recorded per row. See references/codemmlu.md §4."
            ),
            "judge_requests": 0,
            "aggregation": "micro-average over all selected rows",
        },
        "input": {"path": str(input_path), "selected_count": total},
        "rollouts_path": str(rollout_path),
    }
    if failed:
        record["note"] = (
            f"{len(failed)} of {total} items had no usable rollout reply and are counted "
            "as 0 in the denominator; status is 'partial' and NOT leaderboard-comparable."
        )

    se.write_json(output_dir / "eval_record.json", record)
    se.write_json(output_dir / "run_manifest.json", {
        "schema_version": "1.0",
        "created_at": se.utc_now(),
        "run_type": "codemmlu_scoring",
        "dataset_id": dataset_id,
        "status": status,
        "rollout": rollout_meta,
    })

    # Per-subset is always reported (user request 2026-10-12), both on stdout
    # and appended to progress.log by the orchestrator's footer call.
    print("extraction conventions (scored = 'declaration'):")
    for _n in ("declaration", "nostop", "strict", "official"):
        _e = variant_stats.get(_n) or {}
        _a = _e.get("accuracy")
        print(f"  {_n:12s} {'-' if _a is None else f'{_a * 100:.2f}%':>8}   "
              f"no-letter={_e.get('no_letter')}")

    print("per-subset accuracy:")
    for subset, entry in subset_breakdown.items():
        acc = entry["accuracy"]
        shown = "-" if acc is None else f"{acc * 100:.2f}%"
        print(f"  {subset:<22} {shown:>8}   ({entry['correct']}/{entry['total']})")

    print(json.dumps({
        "status": status,
        "coverage": coverage,
        "accuracy": accuracy,
        "accuracy_by_subset": {
            s: e["accuracy"] for s, e in subset_breakdown.items()
        },
        "output_dir": str(output_dir),
    }, ensure_ascii=False))
    return 0 if status == "succeeded" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)

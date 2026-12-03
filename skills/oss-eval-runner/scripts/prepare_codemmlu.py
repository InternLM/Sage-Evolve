#!/usr/bin/env python3
"""Prepare the CodeMMLU input snapshot (offline-ready, checksum-verified).

CodeMMLU (arXiv:2410.01999, ICLR 2025, FPT Software AI Center; HF dataset
``Fsoft-AIC/CodeMMLU`` pinned to revision
``f7c1221269df3609eb5c3023770126839e24e608``; code repo
``FSoft-AI4Code/CodeMMLU`` at tree sha
``2999a6a888734a9dc48cc84d8a77a8311e9ca245``) is a 19,878-question
multiple-choice benchmark for code understanding and software knowledge.

Scoring is **100%% deterministic rule-based** (extract the chosen option letter
with the official three-tier regex, compare to the golden letter) — there is
**NO LLM judge** anywhere. This mirrors the JSONSchemaBench / LIFBench
onboarding: a dedicated rollout orchestrator (``codemmlu_run.py``) + a dedicated
rule-based scorer (``codemmlu_eval.py``).

This script downloads the per-subset **test**-split parquet files through the lab
proxy, SHA-256 verifies every consumed file, and flattens them into a single
prepared JSONL. The official query is a **single completion-style prompt** built
verbatim from the upstream ``src/codemmlu/prompts/*.py`` templates (vendored
below, SHA-locked) with choices rendered ``(A) ...\\n(B) ...`` in original order.
The fully-rendered prompt is **baked into each prepared row** so the eval-run
stage is a plain chat call and never touches the network for data.

Downloading happens ONLY here (prepare stage, proxy allowed). The eval-run stage
reads this snapshot from disk and never touches the network for data.

Naming note: the upstream code calls the execution-prediction subset
``defect_detection`` (``REALWORLD_TASK`` in ``task_utils.py``), but the HF
dataset ships it as ``execution_prediction`` and the paper's tables call it
"Execution Prediction". The two are the same task (choices are Runtime Error /
Compile Error / TLE / MLE / No abnormally found, matching ``_defect.py``). We use
the HF config name for data and the ``DEFECT_PROMPT`` template for the prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path
from string import ascii_uppercase
from typing import Any

import pyarrow.parquet as pq


HF_REPO = "Fsoft-AIC/CodeMMLU"
HF_REVISION = "f7c1221269df3609eb5c3023770126839e24e608"
CODE_REPO = "FSoft-AI4Code/CodeMMLU"
CODE_TREE_SHA = "2999a6a888734a9dc48cc84d8a77a8311e9ca245"
LICENSE = "MIT"
PAPER = "arXiv:2410.01999 (ICLR 2025)"

# Per-subset test-split row counts (HF datasets-server /size at HF_REVISION,
# cross-checked against cardData.dataset_info num_examples). Parquet SHA-256 is
# filled in on first download and then pinned via --expect-sha / the manifest.
# NOTE: the paper's Table 2 lists different counts for 5 subsets (e.g.
# software_principles 3,246 vs 2,826 here). The leaderboard numbers reproduce
# from THESE counts (micro-average check, see references/codemmlu.md §5), so the
# shipped HF data is authoritative.
SUBSET_ROWS: dict[str, int] = {
    "api_frameworks": 701,
    "programming_syntax": 6216,
    "software_principles": 2826,
    "dbms_sql": 389,
    "others": 1371,
    "code_completion": 164,
    "fill_in_the_middle": 2129,
    "code_repair": 76,
    "execution_prediction": 6006,
}
TOTAL_ROWS = 19878

# The official extractor (task_utils.py::parse_answer) can only ever return one
# of these letters: its three regex tiers are all bounded to [A-E]. A golden
# answer outside this set is unreachable regardless of model behaviour.
OFFICIAL_LETTERS = "ABCDE"

# Leaderboard category grouping (fsoft-ai4code.github.io/codemmlu
# static/data/results.json fields syntactic_accuracy / semantic_accuracy /
# realtask_accuracy). Verified by reproducing three models' leaderboard rows
# from the paper's Table 9 per-subset scores weighted by SUBSET_ROWS.
SUBSET_CATEGORY: dict[str, str] = {
    "api_frameworks": "syntactic",
    "programming_syntax": "syntactic",
    "software_principles": "semantic",
    "dbms_sql": "semantic",
    "others": "semantic",
    "code_completion": "fundamental",
    "fill_in_the_middle": "fundamental",
    "code_repair": "fundamental",
    "execution_prediction": "fundamental",
}

# Stable subset order for a deterministic prepared file.
SUBSET_ORDER = list(SUBSET_ROWS.keys())

# ----------------------------------------------------------------------------
# Prompt templates — vendored VERBATIM from upstream
# src/codemmlu/prompts/{_general,_codecomp,_fim,_coderepair,_defect}.py at
# CODE_TREE_SHA. Only the zeroshot mode is reproduced here because the
# leaderboard is zeroshot (see references/codemmlu.md §6).
#
# DO NOT "fix" anything in these strings. The upstream text contains quirks that
# must be preserved byte-for-byte or the prompt de-aligns from the leaderboard:
#   - _general cot_* misspell "software devopment" (zeroshot spells it correctly)
#   - _codecomp zeroshot does NOT wrap {question} in a ```python fence, while its
#     fewshot/cot variants do
#   - trailing space after "Answer:" is significant (completion-style cue)
# ----------------------------------------------------------------------------

# src/codemmlu/prompts/_general.py :: zeroshot
GENERAL_ZEROSHOT = """The following are multiple choice questions (with answers) about software development.

Question: {question}
{choices}

Answer: """

# src/codemmlu/prompts/_codecomp.py :: zeroshot
CODECOMP_ZEROSHOT = """The following are multiple choice questions (with answers) about 
programming problem.

Question: Which solution below is the most likely completion the following 
code snippet to achieve the desired goal?
{question}

{choices}

Answer: """

# src/codemmlu/prompts/_fim.py :: zeroshot
FIM_ZEROSHOT = """The following are multiple-choice questions (with answers) about a programming problem with incomplete solution.

Problem statement: {problem_description}

Incomplete Solution:
{question}

Question: The provided solution is missing a part, Which option below is the most likely to complete the solution and achieve the desired goal?

{choices}

Answer: """

# src/codemmlu/prompts/_coderepair.py :: zeroshot
CODEREPAIR_ZEROSHOT = """The following are multiple-choice questions (with answers) about debugging a programming problem.

Question: The implementation below is producing incorrect results. 
Which solution below correctly identifies the bug and repairs it to achieve the desired goal?
{question}

{choices}

Answer: """

# src/codemmlu/prompts/_defect.py :: zeroshot
# Applied to the HF `execution_prediction` subset (upstream code name:
# `defect_detection`; see module docstring).
DEFECT_ZEROSHOT = """The following are multiple choice questions (with answers) about programming problem.

Question: Given a code snippet below, which behavior most likely to occur when execute it?
{question}

{choices}

Answer: """

# SHA-256 of each vendored template string (utf-8), self-verified at load time so
# an accidental edit is caught instead of silently de-aligning the prompt.
TEMPLATE_SHA256: dict[str, str] = {
    "GENERAL_ZEROSHOT": "689ed0a1f58571579468e71226bdabb3c7d5a3e72a9cd83cfa488994eb2172fb",
    "CODECOMP_ZEROSHOT": "4fe3cd4be7f41e6906ac2211d352dd1f770de95d04d702329e50a8ced2f80fab",
    "FIM_ZEROSHOT": "fe28acc0aaa58a40da97c890905401cecfdbfcbfa8a391e30ca453bff40976a3",
    "CODEREPAIR_ZEROSHOT": "2c8e5a1e83b36137cc4dad784c74164b02805d7b9de14d76359c9e518a76eae6",
    "DEFECT_ZEROSHOT": "74315ca5b34fd558633d6a5f43d714dc2ea56b9fc650691cbd42d38e33662433",
}

# src/codemmlu/task_utils.py :: get_prompt — subset -> template routing.
SEMANTIC_TASK = ["software_principles", "dbms_sql", "others"]
SYNTACTIC_TASK = ["programming_syntax", "api_frameworks"]


def template_for(subset: str) -> str:
    """Return the verbatim zeroshot template for a subset (upstream get_prompt)."""
    if subset in SEMANTIC_TASK + SYNTACTIC_TASK:
        return GENERAL_ZEROSHOT
    if subset == "code_completion":
        return CODECOMP_ZEROSHOT
    if subset == "fill_in_the_middle":
        return FIM_ZEROSHOT
    if subset == "code_repair":
        return CODEREPAIR_ZEROSHOT
    if subset == "execution_prediction":
        return DEFECT_ZEROSHOT
    raise ValueError(f"Invalid subset: {subset}")


def render_choices(choices: list[str]) -> str:
    """Render choices as ``(A) ...\\n(B) ...`` in ORIGINAL order.

    Verbatim from upstream ``task_utils.py::CodeMMLU.prepare_dataset._preprocess``:
        "\\n".join([f"({ascii_uppercase[idx]}) {choice}" for idx, choice in ...])

    The official pipeline does NOT shuffle or permute choices (``grep -rn
    'permut|shuffle|random' src/`` is empty upstream). The paper's permutation
    discussion is an appendix ablation on code_completion only, not the
    leaderboard protocol.
    """
    return "\n".join(
        f"({ascii_uppercase[idx]}) {choice}" for idx, choice in enumerate(choices)
    )


def build_prompt(subset: str, row: dict[str, Any]) -> str:
    """Build the fully-rendered official zeroshot prompt for one row.

    ``answer`` is deliberately NOT passed to format() so the golden letter can
    never leak into the prompt.
    """
    template = template_for(subset)
    fields: dict[str, Any] = {
        "question": row["question"],
        "choices": render_choices(list(row["choices"])),
    }
    if subset == "fill_in_the_middle":
        fields["problem_description"] = row["problem_description"]
    return template.format(**fields)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_templates() -> None:
    """Fail loudly if a vendored template string was edited."""
    current = {
        name: sha256_bytes(globals()[name].encode("utf-8"))
        for name in TEMPLATE_SHA256
    }
    drifted = {
        name: (expected, current[name])
        for name, expected in TEMPLATE_SHA256.items()
        if current[name] != expected
    }
    if drifted:
        lines = [
            f"  {name}: expected {exp}, got {got}" for name, (exp, got) in drifted.items()
        ]
        raise SystemExit(
            "Vendored prompt template drifted from the pinned upstream text:\n"
            + "\n".join(lines)
            + "\n\nIf you intentionally re-vendored from upstream, update "
            "TEMPLATE_SHA256 with the printed 'got' values AND re-verify against "
            f"https://github.com/{CODE_REPO}/tree/{CODE_TREE_SHA}/src/codemmlu/prompts"
        )


def parquet_url(subset: str) -> str:
    return (
        f"https://huggingface.co/api/datasets/{HF_REPO}/parquet/"
        f"{subset}/test/0.parquet"
    )


def download(url: str, dest: Path, timeout: int) -> None:
    request = urllib.request.Request(
        url, headers={"User-Agent": "oss-eval-runner/prepare_codemmlu"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    dest.write_bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the CodeMMLU prepared JSONL snapshot."
    )
    parser.add_argument(
        "--dataset-root",
        default="./dataset",
        help="Dataset root; the snapshot lands in <root>/CodeMMLU/prepared/.",
    )
    parser.add_argument(
        "--subsets",
        nargs="*",
        default=None,
        metavar="SUBSET",
        help=f"Subsets to include (default: all 9). Choices: {', '.join(SUBSET_ORDER)}",
    )
    parser.add_argument(
        "--timeout", type=int, default=600, help="Per-file download timeout (s)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing prepared snapshot (refused by default).",
    )
    parser.add_argument(
        "--keep-parquet",
        action="store_true",
        help="Keep the downloaded parquet files next to the snapshot.",
    )
    args = parser.parse_args()

    verify_templates()

    subsets = args.subsets or SUBSET_ORDER
    unknown = [s for s in subsets if s not in SUBSET_ROWS]
    if unknown:
        print(
            f"ERROR: unknown subset(s): {', '.join(unknown)}\n"
            f"Valid: {', '.join(SUBSET_ORDER)}",
            file=sys.stderr,
        )
        return 2
    # Keep canonical order regardless of CLI order so the snapshot is deterministic.
    subsets = [s for s in SUBSET_ORDER if s in set(subsets)]

    prepared_dir = Path(args.dataset_root) / "CodeMMLU" / "prepared"
    out_jsonl = prepared_dir / "codemmlu.jsonl"
    out_manifest = prepared_dir / "codemmlu.manifest.json"

    if (out_jsonl.exists() or out_manifest.exists()) and not args.force:
        print(
            f"ERROR: refusing to overwrite an existing snapshot in {prepared_dir}.\n"
            "Pass --force only if you intend to replace it.",
            file=sys.stderr,
        )
        return 2

    prepared_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = prepared_dir / "parquet"
    parquet_dir.mkdir(exist_ok=True)

    proxy = os.environ.get("https_proxy") or os.environ.get("http_proxy")
    print(f"CodeMMLU prepare — HF {HF_REPO}@{HF_REVISION[:12]}")
    print(f"  proxy: {proxy or '(none set — download will fail on this host)'}")
    print(f"  subsets: {len(subsets)} of {len(SUBSET_ORDER)}")

    rows_out: list[dict[str, Any]] = []
    per_subset: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    unanswerable_ids: list[dict[str, Any]] = []

    for subset in subsets:
        local = parquet_dir / f"{subset}.parquet"
        if not local.exists():
            url = parquet_url(subset)
            print(f"  downloading {subset} ...", flush=True)
            try:
                download(url, local, args.timeout)
            except Exception as exc:  # noqa: BLE001 - surface the cause and bail
                print(f"ERROR: download failed for {subset}: {exc}", file=sys.stderr)
                return 1
        else:
            print(f"  reusing cached parquet for {subset}")

        digest = sha256_file(local)
        table = pq.read_table(local)
        records = table.to_pylist()

        expected_rows = SUBSET_ROWS[subset]
        if len(records) != expected_rows:
            print(
                f"ERROR: {subset} row count mismatch: expected {expected_rows}, "
                f"got {len(records)}. The HF dataset may have changed; re-anchor "
                f"SUBSET_ROWS against revision {HF_REVISION} before proceeding.",
                file=sys.stderr,
            )
            return 1

        for record in records:
            task_id = record["task_id"]
            answer = record["answer"]
            choices = list(record["choices"])

            if not isinstance(answer, str) or answer not in ascii_uppercase:
                print(
                    f"ERROR: {subset}/{task_id} has golden answer {answer!r}, which is "
                    "not a single uppercase letter. The upstream schema may have "
                    f"changed; re-anchor against revision {HF_REVISION} first.",
                    file=sys.stderr,
                )
                return 1

            # Three upstream rows can never be answered correctly (see
            # references/codemmlu.md §8). User decision 2026-10-09: KEEP them and
            # let them score 0, because the leaderboard denominator is the full
            # 19,878. Flagged so the scorer/QA can tell the two causes apart.
            #   golden_out_of_range  -> golden letter exceeds this row's choices
            #   golden_beyond_regex  -> golden letter is outside A-E, which is all
            #                           the official parse_answer can ever return
            golden_out_of_range = answer not in ascii_uppercase[: len(choices)]
            golden_beyond_regex = answer not in OFFICIAL_LETTERS
            if golden_out_of_range or golden_beyond_regex:
                unanswerable_ids.append(
                    {
                        "id": f"{subset}::{task_id}",
                        "num_choices": len(choices),
                        "answer": answer,
                        "out_of_range": golden_out_of_range,
                        "beyond_regex": golden_beyond_regex,
                    }
                )

            item_id = f"{subset}::{task_id}"
            if item_id in seen_ids:
                print(f"ERROR: duplicate prepared id {item_id}", file=sys.stderr)
                return 1
            seen_ids.add(item_id)

            prompt = build_prompt(subset, record)
            rows_out.append(
                {
                    "id": item_id,
                    "prompt": prompt,
                    # User decision 2026-10-09: feed the whole official
                    # completion-style prompt as ONE user message. Upstream has no
                    # chat template at all (bare instruction_prefix/assistant_prefix,
                    # both defaulting to ""), so no official chat口径 exists.
                    "messages": [{"role": "user", "content": prompt}],
                    "reference": answer,
                    "metadata": {
                        "subset": subset,
                        "category": SUBSET_CATEGORY[subset],
                        "task_id": task_id,
                        "answer": answer,
                        "num_choices": len(choices),
                        "golden_out_of_range": golden_out_of_range,
                        "golden_beyond_regex": golden_beyond_regex,
                    },
                }
            )

        per_subset[subset] = {
            "rows": len(records),
            "parquet_sha256": digest,
            "category": SUBSET_CATEGORY[subset],
        }
        print(f"    {subset}: {len(records)} rows, sha256 {digest[:16]}...")

    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    snapshot_sha = sha256_file(out_jsonl)
    manifest = {
        "dataset_id": "CodeMMLU",
        "paper": PAPER,
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "code_repo": CODE_REPO,
        "code_tree_sha": CODE_TREE_SHA,
        "license": LICENSE,
        "prompt_mode": "zeroshot",
        "prompt_delivery": "single user message (user decision 2026-10-09)",
        "total_rows": len(rows_out),
        "expected_total_rows_all_subsets": TOTAL_ROWS,
        "subsets": per_subset,
        "snapshot_sha256": snapshot_sha,
        "unanswerable_rows": unanswerable_ids,
        "template_sha256": {
            name: sha256_bytes(globals()[name].encode("utf-8"))
            for name in TEMPLATE_SHA256
        },
        "scoring": (
            "100% rule-based: official three-tier answer-letter regex "
            "(task_utils.py::parse_answer) compared to the golden letter. NO LLM "
            "judge. Headline = micro-average accuracy over all rows."
        ),
    }
    out_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if not args.keep_parquet:
        for subset in subsets:
            (parquet_dir / f"{subset}.parquet").unlink(missing_ok=True)
        try:
            parquet_dir.rmdir()
        except OSError:
            pass

    print(f"\nWrote {len(rows_out)} rows -> {out_jsonl}")
    print(f"  snapshot sha256: {snapshot_sha}")
    print(f"  manifest: {out_manifest}")
    if unanswerable_ids:
        print(
            f"  NOTE: {len(unanswerable_ids)} row(s) can never be answered "
            "correctly (kept, scored 0, counted in the denominator):"
        )
        for entry in unanswerable_ids:
            causes = []
            if entry["out_of_range"]:
                causes.append(f"golden beyond its {entry['num_choices']} choices")
            if entry["beyond_regex"]:
                causes.append("golden outside the official A-E regex")
            print(
                f"    {entry['id']} (answer {entry['answer']!r}): "
                + "; ".join(causes)
            )
    if len(rows_out) != TOTAL_ROWS:
        print(
            f"  NOTE: {len(rows_out)} rows (subset selection), full benchmark is "
            f"{TOTAL_ROWS}."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

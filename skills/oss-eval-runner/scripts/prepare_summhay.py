#!/usr/bin/env python3
"""Prepare the SummHay (Summary of a Haystack) Full-setting input snapshot.

One prepared JSONL row per (topic, subtopic) summarization task (100 rows total).
The candidate prompt is built verbatim from the official summarization prompts;
all scoring ground truth (gold insights and their reference document citations)
is embedded in row metadata so scripts/summhay_eval.py needs only this snapshot.

Source: https://github.com/salesforce/summary-of-a-haystack (Apache-2.0),
pinned to commit 837ce0a96d05fd21ea3360c44d83d39fa743c70a. Data is obtained by
`git clone` through the lab proxy (per-file raw.githubusercontent.com is rate
limited; clone is not), then every consumed file is checksum-verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_URL = "https://github.com/salesforce/summary-of-a-haystack.git"
PINNED_COMMIT = "837ce0a96d05fd21ea3360c44d83d39fa743c70a"
LICENSE = "Apache-2.0"

# SHA-256 of every upstream file this script consumes, at PINNED_COMMIT.
PROMPT_SHA256 = {
    "prompts/summarization_conv.txt": "40edcab6efadc031a978964e90a25f5bdc37ed148ee6c5edb0e2a1de0ef9fb2c",
    "prompts/summarization_news.txt": "ebc949c5a1845b83a08effc3e344b21d88619e6a1a0f059ac6b95d02e9a92b18",
}
DATA_SHA256 = {
    "data/topic_conv1.json": "57fa03e38b25ab51be113e7e905e5c4e42a22e4d7de38ddd44da740fc606197f",
    "data/topic_conv2.json": "878a2863a3b5eb447e44bf3db830772d6ded867657a8fa956402f75432bf349a",
    "data/topic_conv3.json": "c23b6e6426cd8ab568c55a1617184f2ceb7ce1aa737a463f834fbaf54e43b21c",
    "data/topic_conv4.json": "1c79ec8c08005ef35c8f8fc2fd04af7ca89c4c9c0a0929071921a06d4963421c",
    "data/topic_conv5.json": "efdcf4c386f5a4ee1d10c3b1aee6e41d251a36d905d7009aa699e00caf3030f2",
    "data/topic_news1.json": "9d58690bf9a6cf15e79d0327ecbfa7c22c5352911ef3fada750173d79bf1c7b5",
    "data/topic_news2.json": "cc94f5bc5ebf6026e8e33c00e4084010d1a5d4baae25d9c7d18c0ca78ce73805",
    "data/topic_news3.json": "d1146addf9f3a10c11746e33700591a3143c7dbbfd07a0c57292704510eaa6af",
    "data/topic_news4.json": "8a8159b8afbe8b56b79c2fb9c8462e6d38651672062b9a243ca95d0c2c8d93da",
    "data/topic_news5.json": "97d0f67e506762804ba89731c323ae41208fd13c8872a41b211f0b885f7c5ccc",
}
# domain per topic file, matching populate_summaries.py --domain choices.
CONV_FILES = [f"data/topic_conv{i}.json" for i in range(1, 6)]
NEWS_FILES = [f"data/topic_news{i}.json" for i in range(1, 6)]

DEFAULT_OUT_DIR = Path("./datasets/SummHay/prepared")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def clone_pinned(dest: Path) -> None:
    """Clone the upstream repo and pin to PINNED_COMMIT."""
    subprocess.run(
        ["git", "clone", "--quiet", REPO_URL, str(dest)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--quiet", PINNED_COMMIT],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != PINNED_COMMIT:
        raise ValueError(f"checked-out commit {head} != pinned {PINNED_COMMIT}")


def read_verified(checkout: Path, rel: str, expected_sha: str) -> bytes:
    path = checkout / rel
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if digest != expected_sha:
        raise ValueError(f"{rel}: SHA-256 mismatch: expected {expected_sha}, got {digest}")
    return data


def build_conv_prompt(template: str, topic: dict, subtopic: dict, docs: list[dict]) -> str:
    docs_str = ""
    for i, doc in enumerate(docs):
        docs_str += f"Conversation {i + 1}:\n{doc['document_text']}\n\n"
    return (
        template
        .replace("[N_conversations]", str(len(docs)))
        .replace("[SCENARIO]", topic["topic"])
        .replace("[PARTICIPANTS]", ", ".join(topic["topic_metadata"]["participants"]))
        .replace("[CONVERSATIONS]", docs_str)
        .replace("[QUERY]", subtopic["query"])
        .replace("[N_insights]", str(len(subtopic["insights"])))
    )


def get_insights_discussed(documents: list[dict], subtopic: dict) -> list[str]:
    """Ported verbatim from populate_summaries.get_insights_discussed."""
    subtopic_insights = set(insight["insight_id"] for insight in subtopic["insights"])
    counter: dict[str, int] = {}
    for doc in documents:
        for insight in doc["insights_included"]:
            if insight in subtopic_insights:
                counter[insight] = counter.get(insight, 0) + 1
    return list(counter.keys())


def build_news_prompt(template: str, topic: dict, subtopic: dict, docs: list[dict]) -> str:
    docs_str = ""
    for i, doc in enumerate(docs):
        docs_str += f"Article {i + 1}:\n{doc['document_text']}\n\n"
    num_insights_discussed = len(get_insights_discussed(docs, subtopic))
    return (
        template
        .replace("[N_articles]", str(len(docs)))
        .replace("[ARTICLES]", docs_str)
        .replace("[TOPIC]", topic["topic"])
        .replace("[N_insights]", str(num_insights_discussed))
        .replace("[SUBTOPIC]", subtopic["subtopic"])
    )


def build_ref_insight2docids(documents: list[dict]) -> dict[str, list[int]]:
    """Gold insight_id -> sorted reference document numbers (1-indexed).

    Ported from utils_eval.build_ref_insight2docids: document number is the
    1-indexed position in the documents list, which equals doc['idx']+1 (both
    verified equal upstream), which equals the citation marker [k] the model
    is instructed to emit.
    """
    mapping: dict[str, set[int]] = {}
    for i, doc in enumerate(documents):
        doc_id = i + 1
        for insight_id in doc["insights_included"]:
            mapping.setdefault(insight_id, set()).add(doc_id)
    return {k: sorted(v) for k, v in mapping.items()}


def build_rows(topic: dict, domain: str, conv_tpl: str, news_tpl: str) -> list[dict[str, Any]]:
    documents = topic["documents"]
    ref_map = build_ref_insight2docids(documents)
    rows = []
    for subtopic in topic["subtopics"]:
        if domain == "conversation":
            prompt = build_conv_prompt(conv_tpl, topic, subtopic, documents)
        else:
            prompt = build_news_prompt(news_tpl, topic, subtopic, documents)

        insights = [
            {"insight_id": ins["insight_id"], "insight": ins["insight"]}
            for ins in subtopic["insights"]
        ]
        # scoring ground truth: reference citations per gold insight
        insight_ref_citations = {
            ins["insight_id"]: ref_map.get(ins["insight_id"], [])
            for ins in subtopic["insights"]
        }
        row = {
            "id": f"{topic['topic_id']}__{subtopic['subtopic_id']}",
            "prompt": prompt,
            "reference": [ins["insight"] for ins in subtopic["insights"]],
            "metadata": {
                "domain": domain,
                "topic_id": topic["topic_id"],
                "subtopic_id": subtopic["subtopic_id"],
                "insights": insights,
                "insight_ref_citations": insight_ref_citations,
                "n_docs": len(documents),
            },
        }
        rows.append(row)
    return rows


def prepare(checkout: Path, out_dir: Path) -> Path:
    out_path = out_dir / "summhay.jsonl"
    manifest_path = out_dir / "summhay.manifest.json"
    if out_path.exists() or manifest_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing output: {out_path} / {manifest_path}"
        )

    conv_tpl = read_verified(
        checkout, "prompts/summarization_conv.txt",
        PROMPT_SHA256["prompts/summarization_conv.txt"],
    ).decode("utf-8")
    news_tpl = read_verified(
        checkout, "prompts/summarization_news.txt",
        PROMPT_SHA256["prompts/summarization_news.txt"],
    ).decode("utf-8")

    all_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rel in CONV_FILES + NEWS_FILES:
        domain = "conversation" if rel in CONV_FILES else "news"
        raw = read_verified(checkout, rel, DATA_SHA256[rel])
        topic = json.loads(raw)
        rows = build_rows(topic, domain, conv_tpl, news_tpl)
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError(f"duplicate id: {row['id']}")
            seen_ids.add(row["id"])
        all_rows.extend(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows)
    out_path.write_text(payload, encoding="utf-8")

    manifest = {
        "dataset": "SummHay",
        "setting": "full",
        "granularity": "topic_subtopic",
        "license": LICENSE,
        "source_repo": REPO_URL,
        "source_commit": PINNED_COMMIT,
        "prompt_sha256": PROMPT_SHA256,
        "data_sha256": DATA_SHA256,
        "output": str(out_path),
        "output_sha256": sha256_bytes(payload.encode("utf-8")),
        "rows": len(all_rows),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUT_DIR),
        help="Directory for the prepared JSONL and manifest",
    )
    parser.add_argument(
        "--official-checkout",
        help="Path to an already-cloned upstream repo (skips network clone)",
    )
    args = parser.parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()

    if args.official_checkout:
        checkout = Path(args.official_checkout).expanduser().resolve()
        out_path = prepare(checkout, out_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="summhay_clone_") as tmp:
            checkout = Path(tmp) / "repo"
            clone_pinned(checkout)
            out_path = prepare(checkout, out_dir)

    print(json.dumps({"status": "ok", "output": str(out_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)

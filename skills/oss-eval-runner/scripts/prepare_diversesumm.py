#!/usr/bin/env python3
"""Prepare the DiverseSumm (multi-document diverse-news summarization) snapshot.

One prepared JSONL row per story (``eid``); 245 rows total. Each row's chat
``messages`` are built VERBATIM by the official long-context summary prompt
(``scripts/prompt_longcontext_llm.py:format_prompt_summary``), so the generic
``self_eval.py`` rollout reproduces the upstream candidate input byte-for-byte.
All scoring ground truth (the story's ``question_answers``) is embedded in row
metadata so scripts/diversesumm_eval.py needs only this snapshot.

Source: https://github.com/salesforce/DiverseSumm (Apache-2.0), pinned to commit
42f22e34f3ad4a99072820eb0a3b0eb0697822ce. Data is obtained by ``git clone``
through the lab proxy, then every consumed file is checksum-verified.

Anchoring note: rather than re-transcribe the official prompt, this script
extracts ``format_prompt_summary`` from the checksum-verified upstream source
and executes THAT code (with ``word_tokenize`` injected) to build every prompt.
The one upstream article that exceeds the 10000-word truncation threshold is
therefore truncated exactly as upstream does it (nltk ``punkt`` required).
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
from typing import Any, Callable


REPO_URL = "https://github.com/salesforce/DiverseSumm.git"
PINNED_COMMIT = "42f22e34f3ad4a99072820eb0a3b0eb0697822ce"
LICENSE = "Apache-2.0"

# SHA-256 of every upstream file this script consumes, at PINNED_COMMIT.
DATA_REL = "data/diverse_summ.json"
DATA_SHA256 = "bbe9ea3e9f2d7c347f277e9ffe5d1ff3d354b1dc7219c274130ebfabd30dbdc6"
PROMPT_SRC_REL = "scripts/prompt_longcontext_llm.py"
PROMPT_SRC_SHA256 = "342019cef74f060c61768c9b146a56ed4da3f223767f12a9d3c865aaa951023b"

DEFAULT_OUT_DIR = Path("./datasets/DiverseSumm/prepared")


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


def load_official_format_prompt(src_text: str) -> Callable[[list[str]], list[dict[str, str]]]:
    """Extract and exec ``format_prompt_summary`` from the verified upstream source.

    The function is sliced out by its ``def``/``return messages`` markers and
    executed in an isolated namespace with ``word_tokenize`` injected (the only
    free name it references besides builtins). This guarantees every prompt is
    produced by the literal upstream code, not a re-transcription.
    """
    start = src_text.index("def format_prompt_summary")
    end = src_text.index("return messages", start) + len("return messages")
    fn_src = src_text[start:end]
    if "format_prompt_summary" not in fn_src or "sentences_string" not in fn_src:
        raise ValueError("could not locate format_prompt_summary in upstream source")
    try:
        from nltk import word_tokenize  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "nltk is required to reproduce upstream article truncation; "
            f"import failed: {exc}"
        ) from exc
    namespace: dict[str, Any] = {"word_tokenize": word_tokenize}
    exec(compile(fn_src, "<official_format_prompt_summary>", "exec"), namespace)
    fn = namespace["format_prompt_summary"]
    return fn


def render_reference(question_answers: list[dict[str, Any]]) -> str:
    """Human-readable rendering of a story's QAs (not sent to any model)."""
    parts: list[str] = []
    for qa in question_answers:
        parts.append(f"Q: {qa['question']}")
        for group in qa.get("answer_groups", []):
            answers = [a.get("answer", "") for a in group]
            parts.append("  - " + " | ".join(answers))
    return "\n".join(parts)


def build_rows(
    data: list[dict[str, Any]],
    format_prompt_summary: Callable[[list[str]], list[dict[str, str]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for instance in data:
        eid = instance["eid"]
        if eid in seen_ids:
            raise ValueError(f"duplicate eid: {eid}")
        seen_ids.add(eid)

        articles = instance["articles"]
        # Upstream feeds ONLY article['content'], in original list order.
        contents = [article["content"] for article in articles]
        messages = format_prompt_summary(contents)
        if (
            not isinstance(messages, list) or len(messages) != 2
            or messages[0].get("role") != "system"
            or messages[1].get("role") != "user"
        ):
            raise ValueError(f"unexpected official prompt shape for eid {eid}")

        question_answers = instance["question_answers"]
        row = {
            "id": eid,
            "messages": messages,
            "reference": render_reference(question_answers),
            "metadata": {
                "eid": eid,
                "n_articles": len(articles),
                # scoring ground truth: verbatim upstream QA structure.
                "question_answers": question_answers,
            },
        }
        rows.append(row)
    return rows


def prepare(checkout: Path, out_dir: Path) -> Path:
    out_path = out_dir / "diversesumm.jsonl"
    manifest_path = out_dir / "diversesumm.manifest.json"
    if out_path.exists() or manifest_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing output: {out_path} / {manifest_path}"
        )

    data_raw = read_verified(checkout, DATA_REL, DATA_SHA256)
    src_raw = read_verified(checkout, PROMPT_SRC_REL, PROMPT_SRC_SHA256)
    data = json.loads(data_raw)
    format_prompt_summary = load_official_format_prompt(src_raw.decode("utf-8"))

    rows = build_rows(data, format_prompt_summary)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out_path.write_text(payload, encoding="utf-8")

    manifest = {
        "dataset": "DiverseSumm",
        "setting": "longcontext",
        "granularity": "story_eid",
        "license": LICENSE,
        "source_repo": REPO_URL,
        "source_commit": PINNED_COMMIT,
        "data_rel": DATA_REL,
        "data_sha256": DATA_SHA256,
        "prompt_src_rel": PROMPT_SRC_REL,
        "prompt_src_sha256": PROMPT_SRC_SHA256,
        "output": str(out_path),
        "output_sha256": sha256_bytes(payload.encode("utf-8")),
        "rows": len(rows),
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
        with tempfile.TemporaryDirectory(prefix="diversesumm_clone_") as tmp:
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

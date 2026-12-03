#!/usr/bin/env python3
"""Shared record validation for the frozen-recipe converters.

The pipeline's recipe is an ordered set of immutable JSONL shards in the
internal dialog format (``messages``, assistant turns may carry
``reasoning_content``, optionally a per-turn ``loss`` flag). Every OSS trainer
wants something else, so each framework ships its own converter — but the part
that decides whether the *supervision contract survives the conversion* is the
same for all of them, and lives here:

- the record shape a text SFT backend can represent at all;
- how ``reasoning_content`` enters the supervised text (an explicit, recorded
  scientific choice, never a default);
- token accounting against a declared length bound;
- the manifest fields that make a conversion reconcilable against the recipe.

What differs per framework is the output format and which recipe properties the
framework's data path cannot honor. Those stay in the framework converter, which
must **block** rather than approximate: a converter that silently drops a loss
mask or truncates a row produces a dataset that no longer matches the recipe the
iteration claims to have trained on.

This module runs on the agent host, not inside the training job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterator

REASONING_MODES = ("inline_think", "field", "drop")
INLINE_THINK_TEMPLATE = "<think>\n{reasoning}\n</think>\n\n{content}"
THINK_TAGS = ("<think>", "</think>")
SUPERVISED_ROLE = "assistant"
# Chat-template control tokens. A record whose *content* carries one of these
# can move the boundary between prompt and supervised answer in any renderer
# that works on rendered text rather than on message objects.
CONTROL_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


class ConversionError(RuntimeError):
    """A record, shard, or reconciliation check violated the conversion contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(obj: Any) -> str:
    payload = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_text(value: Any, field: str, where: str) -> str:
    if not isinstance(value, str):
        raise ConversionError(
            f"{where}: {field} must be a string for a text SFT backend, "
            f"got {type(value).__name__}"
        )
    return value


def normalize_source(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def convert_messages(
    raw_messages: Any, reasoning_mode: str, where: str
) -> list[dict[str, Any]]:
    """Validate one record and render its reasoning per ``reasoning_mode``.

    The returned list is positionally aligned with ``raw_messages``, so a caller
    can map per-turn recipe metadata (such as a ``loss`` flag) onto the
    converted turns by index.
    """

    if not isinstance(raw_messages, list) or not raw_messages:
        raise ConversionError(f"{where}: messages must be a non-empty list")

    converted: list[dict[str, Any]] = []
    assistant_turns = 0
    for index, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise ConversionError(f"{where}: message[{index}] must be an object")
        role = require_text(message.get("role"), f"message[{index}].role", where)
        content = require_text(
            message.get("content"), f"message[{index}].content", where
        )
        reasoning = message.get("reasoning_content")
        if reasoning is not None:
            reasoning = require_text(
                reasoning, f"message[{index}].reasoning_content", where
            )
            if any(tag in reasoning for tag in THINK_TAGS):
                raise ConversionError(
                    f"{where}: message[{index}].reasoning_content already contains "
                    "think tags; the recipe stores raw reasoning and the tags are "
                    "added by the render step"
                )

        entry: dict[str, Any] = {"role": role, "content": content}
        if reasoning:
            if reasoning_mode == "inline_think":
                entry["content"] = INLINE_THINK_TEMPLATE.format(
                    reasoning=reasoning, content=content
                )
            elif reasoning_mode == "field":
                entry["reasoning_content"] = reasoning
        if role == SUPERVISED_ROLE:
            if not entry["content"].strip():
                raise ConversionError(
                    f"{where}: message[{index}] is an empty supervised assistant turn"
                )
            assistant_turns += 1
        converted.append(entry)

    if assistant_turns == 0:
        raise ConversionError(f"{where}: record has no supervised assistant turn")
    return converted


def check_control_markers(messages: list[dict[str, Any]], where: str) -> None:
    """Block records whose text carries chat-template control tokens.

    A renderer that finds supervised spans by searching the rendered string
    (slime's ``qwen3_5`` mask generator does exactly this) will attribute the
    span to the wrong turn, so a single such record silently changes which
    tokens receive loss instead of failing.
    """

    for index, message in enumerate(messages):
        for field in ("content", "reasoning_content"):
            text = message.get(field)
            if not isinstance(text, str):
                continue
            found = [marker for marker in CONTROL_MARKERS if marker in text]
            if found:
                raise ConversionError(
                    f"{where}: message[{index}].{field} contains chat-template "
                    f"control tokens {found}. Rendering this record would move the "
                    "prompt/answer boundary; strip them in the data branch."
                )


def iter_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ConversionError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ConversionError(f"{path}:{line_number}: record must be an object")
            yield line_number, record


def load_tokenizer(model_path: str, framework: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ConversionError(
            "--tokenizer requires the transformers package in this environment"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.chat_template is None:
        raise ConversionError(
            f"tokenizer at {model_path} has no chat template; {framework} renders "
            "multi-turn data through apply_chat_template, so this base model "
            "cannot reproduce the recipe's supervision contract"
        )
    return tokenizer


def count_tokens(tokenizer, messages: list[dict[str, Any]], where: str) -> int:
    try:
        rendered = tokenizer.apply_chat_template(messages, tokenize=True)
    except Exception as exc:  # noqa: BLE001 - template errors are the finding
        raise ConversionError(
            f"{where}: the base model's chat template cannot render this record: {exc}"
        ) from exc
    if isinstance(rendered, Mapping):
        rendered = rendered.get("input_ids")
    if not isinstance(rendered, (list, tuple)) or not all(isinstance(token, int) for token in rendered):
        raise ConversionError(f"{where}: the chat template must return a flat sequence of token IDs")
    return len(rendered)


def summarize_tokens(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {}
    ordered = sorted(lengths)

    def percentile(fraction: float) -> int:
        index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
        return ordered[index]

    return {
        "min": ordered[0],
        "max": ordered[-1],
        "mean": round(statistics.fmean(ordered), 2),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "total": sum(ordered),
    }


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the arguments every recipe converter accepts identically."""

    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="JSONL",
        help="Validated recipe shard; repeat in the exact order the recipe declares",
    )
    parser.add_argument(
        "--output", required=True, help="Destination path (never overwritten)"
    )
    parser.add_argument(
        "--manifest", required=True, help="Destination conversion manifest JSON path"
    )
    parser.add_argument(
        "--reasoning-mode",
        required=True,
        choices=REASONING_MODES,
        help="How assistant.reasoning_content enters the supervised text",
    )
    parser.add_argument(
        "--source-manifest",
        help="Upstream data_recipe/validation record path, recorded for provenance",
    )
    parser.add_argument(
        "--tokenizer",
        help="Base model path; enables chat-template rendering and token statistics",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        help="Declared maximum sequence length; rows above it are reported or blocked",
    )
    parser.add_argument(
        "--on-overlong",
        default="block",
        choices=("block", "report"),
        help="Behavior for rows longer than --max-length (default: block)",
    )
    parser.add_argument(
        "--expected-rows",
        type=int,
        help="Row count declared by the upstream recipe summary; mismatch blocks",
    )
    return parser


def validate_common_arguments(args: argparse.Namespace) -> tuple[list[Path], Path, Path]:
    """Resolve and sanity-check the shared input/output arguments."""

    inputs = [Path(item).expanduser() for item in args.input]
    output = Path(args.output).expanduser()
    manifest_path = Path(args.manifest).expanduser()

    for path in inputs:
        if not path.is_file():
            raise ConversionError(f"recipe shard does not exist: {path}")
    if output.exists():
        raise ConversionError(f"refusing to overwrite existing output: {output}")
    if manifest_path.exists():
        raise ConversionError(f"refusing to overwrite existing manifest: {manifest_path}")
    if len({path.resolve() for path in inputs}) != len(inputs):
        raise ConversionError("the same recipe shard was passed more than once")
    if args.max_length is not None and args.tokenizer is None:
        raise ConversionError("--max-length requires --tokenizer to measure rows")
    return inputs, output, manifest_path


def shard_report(order: int, path: Path, rows: int) -> dict[str, Any]:
    if rows == 0:
        raise ConversionError(f"recipe shard contributed zero rows: {path}")
    return {
        "order": order,
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": rows,
    }


def reconcile(
    args: argparse.Namespace,
    total_rows: int,
    overlong: list[dict[str, Any]],
    overlong_hint: str = "",
) -> None:
    """Apply the blocking cross-checks that make a conversion trustworthy.

    ``overlong_hint`` lets a framework name what its own trainer would do with
    an over-length row, since that consequence differs (verl aborts under
    ``data.truncation=error``; slime does not length-filter list prompts at all).
    """

    if total_rows == 0:
        raise ConversionError("conversion produced zero rows")
    if args.expected_rows is not None and args.expected_rows != total_rows:
        raise ConversionError(
            f"row-count mismatch: recipe declares {args.expected_rows}, "
            f"conversion produced {total_rows}"
        )
    if overlong and args.on_overlong == "block":
        preview = ", ".join(
            f"{item['location']} ({item['tokens']} tokens)" for item in overlong[:5]
        )
        raise ConversionError(
            f"{len(overlong)} rows exceed --max-length {args.max_length}"
            + (f" and {overlong_hint}" if overlong_hint else "")
            + f": {preview}. Resolve them in the data branch; do not raise the "
            "length bound past the model's context window."
        )


def accounting(
    args: argparse.Namespace,
    total_rows: int,
    source_counts: dict[str, int],
    token_lengths: list[int],
    overlong: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "rows": total_rows,
        "expected_rows": args.expected_rows,
        "source_counts": dict(sorted(source_counts.items())),
        "source_ratios": {
            key: round(value / total_rows, 6)
            for key, value in sorted(source_counts.items())
        },
        "token_statistics": summarize_tokens(token_lengths),
        "overlong_rows": len(overlong),
        "overlong_examples": overlong[:20],
        **(extra or {}),
    }


def write_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def print_summary(
    output: Path,
    manifest_path: Path,
    total_rows: int,
    token_statistics: dict[str, Any],
    overlong: list[dict[str, Any]],
    max_length: int | None,
) -> None:
    print(f"wrote {total_rows} rows to {output}")
    print(f"manifest: {manifest_path}")
    if token_statistics:
        print(
            "tokens: "
            f"max={token_statistics['max']} p99={token_statistics['p99']} "
            f"p95={token_statistics['p95']} mean={token_statistics['mean']} "
            f"total={token_statistics['total']}"
        )
    if overlong:
        print(f"WARNING: {len(overlong)} rows exceed max_length {max_length}")

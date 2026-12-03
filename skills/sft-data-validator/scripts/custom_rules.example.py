"""Example custom rule hook for ``validate_sft_jsonl.py --custom-validator``.

Copy this file, uncomment or add the checks required by your training framework
and dataset, and pass it via:

    python3 skills/sft-data-validator/scripts/validate_sft_jsonl.py \
      --input data.jsonl \
      --custom-validator path/to/my_rules.py \
      --output-dir results/validation_run_001

Contract:
  - Define ``validate_record(record: dict) -> str | None``.
  - Return ``None`` if the record passes all custom rules.
  - Return a short, stable reason string (e.g. ``"missing_assistant_turn"``) if
    the record should be rejected.
"""

from __future__ import annotations

from typing import Any

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def validate_record(record: dict[str, Any]) -> str | None:
    messages = record.get("messages", [])

    # 1. Restrict allowed roles.
    for msg in messages:
        if msg.get("role") not in ALLOWED_ROLES:
            return f"unsupported_role_{msg.get('role')}"

    # 2. Require at least one non-empty assistant turn.
    has_assistant = any(
        msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and msg["content"].strip()
        for msg in messages
    )
    if not has_assistant:
        return "missing_nonempty_assistant_turn"

    # 3. Extend below with your own dataset/framework rules, for example:
    #    - Role alternation (no consecutive user/assistant turns)
    #    - Reasoning field policy (e.g. separate `reasoning_content` vs `<think>` tags)
    #    - Multi-turn `loss` mask validation (boolean `loss`, at least one supervised turn)
    #    - Tool-call schema validation (`tool_calls[].function.name` / `arguments`)
    #    - Multimodal content block validation (`image_url`, `video_url`, etc.)
    #    - Sequence length / character limits / required metadata fields
    return None

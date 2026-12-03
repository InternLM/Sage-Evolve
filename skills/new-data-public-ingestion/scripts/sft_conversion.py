from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, TextIO


TEXT_DATA_FORMAT_TYPE = "chat_messages"


def stable_hash(obj: Any) -> str:
    payload = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {type(value).__name__}")
    value = value.strip()
    if not value:
        raise ValueError(f"{field} must not be empty")
    return value


def optional_reasoning(value: Any, field: str = "reasoning_content") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string or null, got {type(value).__name__}")
    value = value.strip()
    return value or None


def make_text_sft_record(
    *,
    user_content: str,
    assistant_content: str,
    reasoning_content: str | None,
    source: str,
    metadata: dict[str, Any],
    ground_truth: str | list[str] | None = None,
) -> dict[str, Any]:
    user_content = require_nonempty_text(user_content, "user_content")
    assistant_content = require_nonempty_text(assistant_content, "assistant_content")
    reasoning_content = optional_reasoning(reasoning_content)

    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": assistant_content,
    }
    if reasoning_content is not None:
        assistant["reasoning_content"] = reasoning_content

    record: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": user_content},
            assistant,
        ],
        "source": [source],
        "metadata": metadata,
    }
    if ground_truth is not None:
        record["ground_truth"] = ground_truth
    return record


class AtomicJsonlWriter:
    """Write a new JSONL atomically without overwriting an existing output."""

    def __init__(self, output: str | Path) -> None:
        self.output = Path(output)
        self.temp_path: Path | None = None
        self.file: TextIO | None = None

    def __enter__(self) -> "AtomicJsonlWriter":
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if self.output.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {self.output}")
        fd, name = tempfile.mkstemp(
            prefix=f".{self.output.name}.",
            suffix=".part",
            dir=self.output.parent,
        )
        os.close(fd)
        self.temp_path = Path(name)
        self.file = self.temp_path.open("w", encoding="utf-8")
        return self

    def write(self, record: dict[str, Any]) -> None:
        if self.file is None:
            raise RuntimeError("writer is not open")
        self.file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.file is not None:
            self.file.close()
        if self.temp_path is None:
            return
        if exc_type is not None:
            self.temp_path.unlink(missing_ok=True)
            return
        try:
            os.link(self.temp_path, self.output)
        finally:
            self.temp_path.unlink(missing_ok=True)


def require_new_manifest(path: str | Path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing manifest: {path}")
    return path

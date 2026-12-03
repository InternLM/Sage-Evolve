"""Backend-agnostic stage output schema, result types, and abort signals."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


OUTPUT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["succeeded", "waiting", "blocked", "failed", "skipped"],
        },
        "summary": {"type": "string"},
        "outputs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["name", "path"],
                "additionalProperties": False,
            },
        },
        "artifacts": {"type": "array", "items": {"type": "string"}},
        "metrics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["name", "value"],
                "additionalProperties": False,
            },
        },
        "next_actions": {"type": "array", "items": {"type": "string"}},
        "failure_class": {
            "type": "string",
            "enum": [
                "none",
                "input",
                "evidence",
                "infrastructure",
                "scheduling",
                "data",
                "training",
                "evaluation",
                "agent",
                "unknown",
            ],
        },
    },
    "required": [
        "status",
        "summary",
        "outputs",
        "artifacts",
        "metrics",
        "next_actions",
        "failure_class",
    ],
    "additionalProperties": False,
}


def strip_schema_ref(schema: dict[str, Any]) -> dict[str, Any]:

    stripped = dict(schema)
    stripped.pop("$schema", None)
    return stripped


def inline_output_schema() -> dict[str, Any]:

    return strip_schema_ref(OUTPUT_SCHEMA)


@dataclass(frozen=True)
class AgentResult:

    return_code: int
    output: dict[str, Any] | None
    attempt_dir: Path
    thread_id: str | None
    error: str | None = None
    failure_class_hint: str | None = None


class AbortRequested(BaseException):
    pass


class AbortSignal:

    def __init__(self) -> None:
        self._event = threading.Event()

    def request(self) -> None:

        self._event.set()

    def clear(self) -> None:

        self._event.clear()

    def is_set(self) -> bool:

        return self._event.is_set()

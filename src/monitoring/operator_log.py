"""Operator session transcript capture into experiment logs."""

from __future__ import annotations

import os
from pathlib import Path

from src.core.config import PipelineConfig
from src.core.redaction import redact_text


def operator_log_dir(config: PipelineConfig) -> Path:

    return config.campaign_root / "logs" / "operator_session"


def locate_transcript(session_id: str, home: Path | None = None) -> Path | None:

    if not session_id:
        return None
    try:
        projects_root = (home or Path.home()) / ".claude" / "projects"
        matches = sorted(projects_root.glob(f"*/{session_id}.jsonl"))
    except OSError:
        return None
    return matches[0] if matches else None


def snapshot_operator_transcript(
    config: PipelineConfig, session_id: str, *, home: Path | None = None
) -> Path | None:

    if not session_id:
        return None
    source = locate_transcript(session_id, home=home)
    if source is None:
        return None
    destination = operator_log_dir(config) / f"{session_id}.jsonl"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        with source.open("r", encoding="utf-8", errors="replace") as reader, temporary.open(
            "w", encoding="utf-8"
        ) as writer:
            for line in reader:
                writer.write(redact_text(line))
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)
    except OSError:
        return None
    return destination

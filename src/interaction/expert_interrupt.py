"""Expert interrupt inbox, durable guidance ledger, and live signal handling."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.core.redaction import redact_text
from src.core.stages import EVAL_STAGE_IDS, STAGE_BY_ID, dependents_closure, ordered_stage_ids
from src.core.state import atomic_write_json, utc_now


SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
REQUESTED_ACTIONS = ("note", "stop", "rollback", "abort")
_EXTERNAL_JOB_STAGES = {"sft_runner", "self_eval_runner"}
_EXTERNAL_JOB_ARTIFACT_GLOBS = {
    "sft_runner": ("train_submission.json",),
    "self_eval_runner": ("self_eval",),
}
_MAX_FIELD_CHARS = 8000


def inbox_dir(config: PipelineConfig) -> Path:

    return config.iteration_root / ".pipeline" / "expert_inbox"


def guidance_log_path(config: PipelineConfig) -> Path:

    return config.campaign_root / "logs" / "expert_guidance.jsonl"


def support_marker_path(config: PipelineConfig) -> Path:

    return config.iteration_root / ".pipeline" / "expert_interrupt.supported"


def write_support_marker(config: PipelineConfig, pid: int) -> Path:

    path = support_marker_path(config)
    atomic_write_json(path, {"pid": pid, "ts": utc_now()})
    return path


def read_support_marker_pid(config: PipelineConfig) -> int | None:

    path = support_marker_path(config)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    pid = data.get("pid") if isinstance(data, dict) else None
    return int(pid) if isinstance(pid, int) else None


def clear_support_marker(config: PipelineConfig) -> None:

    try:
        support_marker_path(config).unlink()
    except OSError:
        pass


def _clip(value: str) -> str:

    return redact_text(str(value)[:_MAX_FIELD_CHARS])


def build_inbox_record(
    *,
    message: str,
    target_skills: list[str],
    conversation_context: list[str],
    requested_action: str,
    author: str,
    rollback_to: str | None = None,
) -> dict[str, Any]:

    if not message or not message.strip():
        raise ValueError("expert message must be non-empty")
    if requested_action not in REQUESTED_ACTIONS:
        raise ValueError(f"requested_action must be one of {REQUESTED_ACTIONS}")
    for skill in target_skills:
        if not SAFE_ID.fullmatch(skill):
            raise ValueError(f"invalid target skill name: {skill!r}")
    if requested_action in ("rollback", "abort"):
        if not rollback_to:
            raise ValueError(f"{requested_action} action requires rollback_to stage id")
        if rollback_to not in STAGE_BY_ID:
            raise ValueError(f"unknown rollback_to stage: {rollback_to!r}")
    elif rollback_to is not None:
        raise ValueError("rollback_to is only valid with the rollback/abort action")
    return {
        "id": uuid.uuid4().hex,
        "ts": utc_now(),
        "message": _clip(message),
        "target_skills": list(target_skills),
        "conversation_context": [_clip(item) for item in conversation_context],
        "requested_action": requested_action,
        "author": _clip(author) if author else "",
        "rollback_to": rollback_to if requested_action in ("rollback", "abort") else None,
    }


def write_inbox_record(config: PipelineConfig, record: dict[str, Any]) -> Path:

    path = inbox_dir(config) / f"{record['id']}.json"
    atomic_write_json(path, record)
    return path


def read_inbox(config: PipelineConfig) -> list[tuple[Path, dict[str, Any]]]:

    directory = inbox_dir(config)
    if not directory.is_dir():
        return []
    entries: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(record, dict):
            entries.append((path, record))
    entries.sort(key=lambda item: str(item[1].get("ts", "")))
    return entries


def append_guidance_log(config: PipelineConfig, record: dict[str, Any]) -> Path:

    path = guidance_log_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return path


def current_stage_id(config: PipelineConfig, state: dict[str, Any]) -> str | None:

    for stage_id in config.enabled_stages:
        if state["stages"].get(stage_id, {}).get("status") not in {
            "succeeded",
            "skipped",
        }:
            return stage_id
    return None


def latest_eval_metrics(config: PipelineConfig, state: dict[str, Any]) -> dict[str, Any] | None:

    stages = state.get("stages", {})
    candidates: list[str] = []
    if config.primary_eval_stage:
        candidates.append(config.primary_eval_stage)
    candidates.extend(s for s in EVAL_STAGE_IDS if s not in candidates)
    record_path = None
    for stage_id in candidates:
        record_path = stages.get(stage_id, {}).get("outputs", {}).get("eval_record")
        if record_path:
            break
    if not record_path:
        return None
    try:
        record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    metrics = record.get("metrics", {}) if isinstance(record, dict) else {}
    if not isinstance(metrics, dict):
        return None
    keys = (
        "accuracy",
        "trusted_baseline_accuracy",
        "delta_vs_trusted_baseline_accuracy_points",
        "direct_parent_accuracy",
        "delta_vs_parent_accuracy_points",
    )
    picked = {key: metrics[key] for key in keys if key in metrics}
    if isinstance(record, dict):
        for key in ("target_accuracy", "target_reached"):
            if key in record:
                picked[key] = record[key]
    return picked or None


def runtime_snapshot(
    config: PipelineConfig, state: dict[str, Any], upcoming_stage_id: str | None
) -> dict[str, Any]:

    statuses = {
        stage_id: state["stages"].get(stage_id, {}).get("status")
        for stage_id in config.enabled_stages
    }
    completed = [
        stage_id
        for stage_id in config.enabled_stages
        if statuses.get(stage_id) in {"succeeded", "skipped"}
    ]
    return {
        "iteration_id": config.iteration_id,
        "stage_boundary": upcoming_stage_id,
        "current_stage": current_stage_id(config, state),
        "last_committed_stage": completed[-1] if completed else None,
        "pipeline_status_snapshot": statuses,
        "latest_eval": latest_eval_metrics(config, state),
    }


def build_guidance_record(
    config: PipelineConfig,
    state: dict[str, Any],
    inbox_record: dict[str, Any],
    *,
    upcoming_stage_id: str | None,
    action_taken: str,
    reset_stages: list[str] | None = None,
) -> dict[str, Any]:

    snapshot = runtime_snapshot(config, state, upcoming_stage_id)
    return {
        "ts": utc_now(),
        "inbox_id": inbox_record.get("id"),
        "message": inbox_record.get("message", ""),
        "target_skills": list(inbox_record.get("target_skills", [])),
        "conversation_context": list(inbox_record.get("conversation_context", [])),
        "requested_action": inbox_record.get("requested_action", "note"),
        "author": inbox_record.get("author", ""),
        "action_taken": action_taken,
        "rollback_to": inbox_record.get("rollback_to"),
        "reset_stages": list(reset_stages) if reset_stages else [],
        **snapshot,
    }


def pending_guidance_dir(config: PipelineConfig) -> Path:

    return config.iteration_root / ".pipeline" / "pending_guidance"


def _pending_guidance_path(config: PipelineConfig, stage_id: str) -> Path:
    if stage_id not in STAGE_BY_ID:
        raise ValueError(f"unknown stage for pending guidance: {stage_id!r}")
    return pending_guidance_dir(config) / f"{stage_id}.json"


def read_pending_guidance(config: PipelineConfig, stage_id: str) -> list[dict[str, Any]]:

    path = _pending_guidance_path(config, stage_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    guidance = data.get("guidance") if isinstance(data, dict) else None
    return list(guidance) if isinstance(guidance, list) else []


def write_pending_guidance(
    config: PipelineConfig, stage_id: str, entry: dict[str, Any]
) -> Path:

    path = _pending_guidance_path(config, stage_id)
    existing = read_pending_guidance(config, stage_id)
    existing.append(entry)
    atomic_write_json(path, {"stage_id": stage_id, "guidance": existing})
    return path


def clear_pending_guidance(config: PipelineConfig, stage_id: str) -> None:

    try:
        _pending_guidance_path(config, stage_id).unlink()
    except (OSError, ValueError):
        pass


def _external_job_artifact_dir(config: PipelineConfig, stage_id: str) -> Path:

    return config.iteration_root / stage_id / "results"


def _stage_attempt_dir(config: PipelineConfig, stage_id: str) -> Path:

    return config.iteration_root / ".pipeline" / "stages" / stage_id


def reset_stages_to_pending(
    config: PipelineConfig, state: dict[str, Any], stage_ids: list[str]
) -> list[str]:

    enabled = set(config.enabled_stages)
    reset: list[str] = []
    for stage_id in stage_ids:
        if stage_id not in enabled:
            continue
        entry = state["stages"].get(stage_id)
        if entry is None:
            continue
        entry.update(
            {
                "status": "pending",
                "attempts": 0,
                "summary": "",
                "outputs": {},
                "artifacts": [],
                "failure_class": None,
                "started_at": None,
                "completed_at": None,
            }
        )
        entry.pop("supervisor_decision", None)
        attempt_root = _stage_attempt_dir(config, stage_id)
        if attempt_root.is_dir():
            for attempt_dir in attempt_root.glob("attempt_*"):
                try:
                    shutil.rmtree(attempt_dir)
                except OSError:
                    pass
        if stage_id in _EXTERNAL_JOB_STAGES:
            artifact_dir = _external_job_artifact_dir(config, stage_id)
            for pattern in _EXTERNAL_JOB_ARTIFACT_GLOBS.get(stage_id, ()):
                for artifact in artifact_dir.glob(pattern):
                    try:
                        if artifact.is_dir():
                            shutil.rmtree(artifact)
                        else:
                            artifact.unlink()
                    except OSError:
                        pass
        reset.append(stage_id)
    return reset


def apply_rollback(
    config: PipelineConfig,
    state: dict[str, Any],
    inbox_record: dict[str, Any],
    guidance_log: Path,
) -> list[str]:

    rollback_to = inbox_record.get("rollback_to")
    if not rollback_to or rollback_to not in STAGE_BY_ID:
        return []
    targets = dependents_closure({rollback_to})
    ordered = [s for s in ordered_stage_ids() if s in targets]
    reset = reset_stages_to_pending(config, state, ordered)
    if rollback_to not in reset:
        return reset
    inbox_id = str(inbox_record.get("id", ""))
    write_pending_guidance(
        config,
        rollback_to,
        {
            "inbox_id": inbox_id,
            "ts": utc_now(),
            "message": inbox_record.get("message", ""),
            "conversation_context": list(
                inbox_record.get("conversation_context", [])
            ),
            "author": inbox_record.get("author", ""),
            "evidence": f"{guidance_log}#inbox={inbox_id}",
        },
    )
    return reset

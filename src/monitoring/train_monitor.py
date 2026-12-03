"""Lightweight local monitor for launched bash training runs."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.core.config import PipelineConfig
from src.core.state import atomic_write_json, utc_now


@dataclass(frozen=True)
class MonitorResult:
    status: str
    summary: str
    outputs: dict[str, str]
    artifacts: list[str]
    metrics: list[dict[str, str]]
    failure_class: str
    next_actions: list[str]


def _read_proc_stat(pid: int) -> tuple[str, str] | None:

    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    end = raw.rfind(")")
    if end == -1:
        return None
    fields = raw[end + 2 :].split()
    if len(fields) <= 19:
        return None
    return fields[0], fields[19]


def _check_pid_alive(pid: int, expected_start_ticks: str = "") -> tuple[bool, str]:

    if pid <= 0:
        return False, "invalid_pid"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, "not_found"
    except PermissionError:
        return True, "running"

    proc_stat = _read_proc_stat(pid)
    if proc_stat is not None:
        state, actual_start_ticks = proc_stat
        if state == "Z":
            return False, "zombie"
        if expected_start_ticks and actual_start_ticks != expected_start_ticks:
            return False, "pid_reused"
        return True, f"proc_state={state}"
    return True, "alive"


def _tail_text(path: Path | None, max_lines: int = 30) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


class LightweightTrainMonitor:

    def __init__(
        self,
        config: PipelineConfig,
        command_runner: Callable[..., Any] | None = None,
    ):
        self.config = config
        self.command_runner = command_runner
        self.results_dir = config.iteration_root / "results"
        self.logs_dir = config.iteration_root / "logs"
        self.checkpoints_dir = config.iteration_root / "checkpoints"

    def _resolve_iteration_path(self, raw_path: str | None, fallback: Path | None = None) -> Path | None:
        if not raw_path or not isinstance(raw_path, str):
            return fallback
        candidate = Path(raw_path).expanduser()
        if candidate.is_absolute():
            return candidate
        anchored_campaign = self.config.iteration_root.parent / candidate
        if anchored_campaign.exists() or anchored_campaign.parent.exists():
            return anchored_campaign
        return self.config.iteration_root / candidate

    def _load_submission(self) -> tuple[Path, dict[str, Any]]:
        path = self.results_dir / "train_submission.json"
        if not path.is_file():
            raise RuntimeError(f"missing train submission record: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("job_id", "work_dir"):
            if not isinstance(payload.get(key), str) or not payload[key]:
                raise RuntimeError(f"train submission is missing {key}")
        return path, payload

    @staticmethod
    def _parse_pid(submission: dict[str, Any], pid_file: Path | None) -> int | None:
        raw_pid = submission.get("pid")
        if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0:
            return raw_pid
        if isinstance(raw_pid, str) and raw_pid.strip().isdigit():
            value = int(raw_pid.strip())
            return value if value > 0 else None
        if pid_file is not None and pid_file.is_file():
            text = pid_file.read_text(encoding="utf-8", errors="replace").strip()
            if text.isdigit() and int(text) > 0:
                return int(text)
        return None

    @staticmethod
    def _read_exit_code(exit_code_path: Path | None) -> int | None:
        if exit_code_path is None or not exit_code_path.is_file():
            return None
        text = exit_code_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return None
        try:
            return int(text.splitlines()[0].strip())
        except ValueError as exc:
            raise RuntimeError(f"unreadable exit code in {exit_code_path}: {text!r}") from exc

    def _query(self, submission: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
        exit_code_path = self._resolve_iteration_path(
            submission.get("exit_code_path"),
            fallback=self.logs_dir / "train.exit_code",
        )
        pid_file = self._resolve_iteration_path(
            submission.get("pid_file"),
            fallback=self.logs_dir / "train.pid",
        )
        train_log_path = self._resolve_iteration_path(
            submission.get("train_log_path") or submission.get("log_path"),
            fallback=self.logs_dir / "train.log",
        )
        pid = self._parse_pid(submission, pid_file)
        expected_start_ticks = str(submission.get("pid_start_ticks") or "").strip()

        def format_detail(header: str) -> str:
            parts = [header]
            if train_log_path is not None:
                parts.append(f"train_log={train_log_path}")
                tail = _tail_text(train_log_path)
                if tail:
                    parts.append("--- train.log tail ---")
                    parts.append(tail)
            return "\n".join(parts) + "\n"

        exit_code = self._read_exit_code(exit_code_path)
        if exit_code is not None:
            state = "completed" if exit_code == 0 else "failed"
            info = {"exit_code": exit_code, "pid": pid, "alive": 0}
            return state, info, format_detail(f"state={state} exit_code={exit_code} pid={pid}")

        if pid is None:
            raise RuntimeError(
                "train submission has neither an exit_code_path file nor a valid pid "
                f"(checked {exit_code_path} and {pid_file})"
            )

        alive, reason = _check_pid_alive(pid, expected_start_ticks)
        if alive:
            info = {"pid": pid, "alive": 1, "detail": reason}
            return "running", info, format_detail(f"state=running pid={pid} ({reason})")

        exit_code = self._read_exit_code(exit_code_path)
        if exit_code is not None:
            state = "completed" if exit_code == 0 else "failed"
            info = {"exit_code": exit_code, "pid": pid, "alive": 0}
            return state, info, format_detail(f"state={state} exit_code={exit_code} pid={pid}")

        info = {"pid": pid, "alive": 0, "reason": reason}
        return (
            "terminated_without_exit_code",
            info,
            format_detail(
                f"state=terminated_without_exit_code pid={pid} reason={reason} "
                f"exit_code_path={exit_code_path}"
            ),
        )

    @staticmethod
    def _normalized_status(process_state: str) -> str:
        state = process_state.lower()
        if state == "running":
            return "running"
        if state == "completed":
            return "completed"
        if state in {"failed", "terminated_without_exit_code"}:
            return "failed"
        return "unknown"

    @staticmethod
    def _classify_terminal_failure(
        process_state: str, process_info: dict[str, Any]
    ) -> tuple[str, str, list[str]]:

        if process_state == "terminated_without_exit_code":
            return (
                "infrastructure",
                "exited without writing an exit code "
                "(externally killed, OOM-killed, or host restarted before completion)",
                [
                    "inspect logs/train.log and host dmesg/OOM logs; treat as an "
                    "infrastructure interruption and relaunch cleanly if safe"
                ],
            )
        exit_code = process_info.get("exit_code")
        return (
            "training",
            f"exited with non-zero status {exit_code}",
            ["inspect logs/train.log and diagnose the training or export failure before any retry"],
        )

    def _snapshot_on_change(
        self,
        previous: dict[str, Any],
        current: dict[str, Any],
        raw_output: str,
        *,
        force: bool = False,
    ) -> list[str]:
        if not (previous.get("status") != current.get("status") or force):
            return []
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now().replace("-", "").replace(":", "").replace(".", "")
        snapshot = self.logs_dir / f"train_status_{stamp}.json"
        atomic_write_json(snapshot, current)
        raw_path = self.logs_dir / f"train_monitor_{stamp}.txt"
        raw_path.write_text(raw_output, encoding="utf-8")
        return [str(snapshot), str(raw_path)]

    def _resolve_work_dir(self, submission: dict[str, Any]) -> Path:

        work_dir = Path(submission["work_dir"]).expanduser()
        if work_dir.is_absolute() and work_dir.exists():
            return work_dir
        anchored = self.config.iteration_root.parent / work_dir
        if anchored.exists():
            return anchored
        return self.checkpoints_dir

    def _validate_checkpoint(self, submission: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        work_dir = self._resolve_work_dir(submission)
        candidates = sorted(
            (path for path in work_dir.rglob("hf-*") if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            raise RuntimeError(f"training completed but no hf-* checkpoint exists under {work_dir}")
        checkpoint = candidates[-1]
        required = ("config.json", "tokenizer_config.json", "tokenizer.json")
        missing_metadata = [name for name in required if not (checkpoint / name).is_file()]
        index_path = checkpoint / "model.safetensors.index.json"
        if not index_path.is_file():
            raise RuntimeError(f"checkpoint is missing model.safetensors.index.json: {checkpoint}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"checkpoint has an invalid weight_map: {index_path}")
        shards = sorted(set(weight_map.values()))
        missing_shards = [
            name for name in shards
            if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0
        ]
        partials = [
            path.name for path in checkpoint.iterdir()
            if path.name.endswith((".tmp", ".partial", ".incomplete"))
        ]
        if missing_metadata or missing_shards or partials:
            raise RuntimeError(
                "checkpoint validation failed: "
                f"missing_metadata={missing_metadata}, "
                f"missing_or_empty_shards={missing_shards}, partials={partials}"
            )
        payload = {
            "iteration": self.config.iteration_id,
            "job_id": submission["job_id"],
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_step": _checkpoint_step(checkpoint.name),
            "validation_status": "passed",
            "validated_at": utc_now(),
            "unique_complete_export": True,
            "tensor_count": len(weight_map),
            "shard_count": len(shards),
            "missing_shards": 0,
            "empty_shards": 0,
            "temporary_or_partial_files": 0,
            "required_metadata_present": [*required, index_path.name],
        }
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        record = self.checkpoints_dir / "final_checkpoint.json"
        atomic_write_json(record, payload)
        return record, payload

    def poll(self) -> MonitorResult:
        submission_path, submission = self._load_submission()
        frozen_path = self.results_dir / "frozen_train_config.json"
        if not frozen_path.is_file():
            raise RuntimeError(f"missing frozen train config: {frozen_path}")
        status_path = self.results_dir / "train_status.json"
        previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        try:
            process_state, process_info, raw_output = self._query(submission)
            normalized = self._normalized_status(process_state)
            current = dict(previous)
            current.update({
                "iteration": self.config.iteration_id,
                "job_id": submission["job_id"],
                "job_name": submission.get("job_name", submission["job_id"]),
                "launcher": submission.get("launcher", "local_bash"),
                "pid": process_info.get("pid"),
                "status": normalized,
                "process_state": process_state,
                "exit_code": process_info.get("exit_code"),
                "failure_class": None,
                "work_dir": submission["work_dir"],
                "updated_at": utc_now(),
            })
            current.setdefault("progress", {})
            current.setdefault("final_checkpoint", "")
            current.setdefault("checkpoint_step", None)
            current.setdefault("started_at", submission.get("started_at", ""))
            current.setdefault("finished_at", "")
            atomic_write_json(status_path, current)
            artifacts = self._snapshot_on_change(previous, current, raw_output)

            if normalized in {"running", "unknown"}:
                return MonitorResult(
                    "waiting",
                    f"training run {submission['job_id']} (pid={process_info.get('pid')}) is {process_state}",
                    {},
                    [str(status_path), *artifacts],
                    [
                        {"name": "process_state", "value": process_state},
                        {"name": "pid", "value": str(process_info.get("pid") or "")},
                    ],
                    "none",
                    ["poll the same local training run; do not relaunch"],
                )
            if normalized == "failed":
                failure_class, reason_fragment, next_actions = self._classify_terminal_failure(
                    process_state, process_info
                )
                current["failure_class"] = failure_class
                current["finished_at"] = utc_now()
                atomic_write_json(status_path, current)
                if not artifacts:
                    artifacts.extend(
                        self._snapshot_on_change(previous, current, raw_output, force=True)
                    )
                return MonitorResult(
                    "failed",
                    f"training run {submission['job_id']} {reason_fragment} "
                    f"(process_state={process_state})",
                    {},
                    [str(status_path), *dict.fromkeys(artifacts)],
                    [
                        {"name": "process_state", "value": process_state},
                        {"name": "exit_code", "value": str(process_info.get("exit_code", ""))},
                        {"name": "failure_class", "value": failure_class},
                    ],
                    failure_class,
                    next_actions,
                )

            record, checkpoint = self._validate_checkpoint(submission)
            current.update({
                "status": "completed",
                "final_checkpoint": checkpoint["checkpoint"],
                "checkpoint_step": checkpoint["checkpoint_step"],
                "finished_at": utc_now(),
            })
            atomic_write_json(status_path, current)
            artifacts.extend(self._snapshot_on_change(previous, current, raw_output, force=True))
            return MonitorResult(
                "succeeded",
                f"training run {submission['job_id']} completed with a validated checkpoint",
                {
                    "train_submission": str(submission_path),
                    "frozen_train_config": str(frozen_path),
                    "train_status": str(status_path),
                    "final_checkpoint": str(record),
                },
                [str(status_path), str(record), *dict.fromkeys(artifacts)],
                [
                    {"name": "process_state", "value": process_state},
                    {"name": "checkpoint", "value": checkpoint["checkpoint"]},
                ],
                "none",
                ["evaluate the validated final checkpoint"],
            )
        except Exception as exc:
            current = dict(previous)
            current.update({
                "iteration": self.config.iteration_id,
                "job_id": submission["job_id"],
                "launcher": submission.get("launcher", "local_bash"),
                "status": "monitor_error",
                "failure_class": "infrastructure",
                "error": str(exc),
                "updated_at": utc_now(),
            })
            atomic_write_json(status_path, current)
            artifacts = self._snapshot_on_change(previous, current, str(exc), force=True)
            return MonitorResult(
                "waiting",
                f"train monitor error: {exc}",
                {},
                [str(status_path), *artifacts],
                [{"name": "monitor_error", "value": str(exc)}],
                "none",
                ["retry monitoring the same local training run; do not relaunch"],
            )


def _checkpoint_step(name: str) -> int | None:
    match = re.fullmatch(r"hf-(\d+)", name)
    return int(match.group(1)) if match else None

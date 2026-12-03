"""Codex CLI harness adapter."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.harness.contract import (
    OUTPUT_SCHEMA,
    AbortRequested,
    AbortSignal,
    AgentResult,
)
from src.harness.executor import AttemptPaths, StageExecutorBase
from src.harness.process import (
    ABORT_POLL_SECONDS,
    drain_stream,
    run_child,
    wait_with_abort,
)
from src.harness.prompt import build_prompt


__all__ = [
    "ABORT_POLL_SECONDS",
    "AbortRequested",
    "AbortSignal",
    "AgentResult",
    "CAPACITY_ERROR_TEXT",
    "CodexExecutor",
    "OUTPUT_SCHEMA",
    "build_prompt",
    "drain_stream",
    "run_child",
    "wait_with_abort",
]

_drain_stream = drain_stream
_wait_with_abort = wait_with_abort
_ABORT_POLL_SECONDS = ABORT_POLL_SECONDS


CAPACITY_ERROR_TEXT = "Selected model is at capacity"


def _thread_id_from_events(path: Path) -> str | None:

    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "thread.started" and isinstance(
                event.get("thread_id"), str
            ):
                return event["thread_id"]
    return None


def _run_codex_child(
    command: list[str],
    prompt: str,
    environment: dict[str, str],
    events_path: Path,
    stderr_path: Path,
    timeout_seconds: int,
    *,
    abort: "AbortSignal | None" = None,
) -> tuple[int, bool, str | None]:

    return run_child(
        command,
        prompt,
        environment,
        events_path,
        stderr_path,
        timeout_seconds,
        abort=abort,
        start_error_label="Codex",
    )


def _isolated_codex_environment(config: PipelineConfig) -> tuple[dict[str, str], Path]:

    source_home = Path(
        os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))
    ).expanduser()
    source_auth = source_home / "auth.json"
    if not source_auth.is_file():
        raise OSError(f"Codex authentication file not found: {source_auth}")

    runtime_home = config.iteration_root / ".pipeline" / "codex_home"
    runtime_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    runtime_home.chmod(0o700)
    runtime_auth = runtime_home / "auth.json"
    temporary_auth = runtime_home / ".auth.json.tmp"
    shutil.copyfile(source_auth, temporary_auth)
    temporary_auth.chmod(0o600)
    os.replace(temporary_auth, runtime_auth)

    environment = os.environ.copy()
    environment["CODEX_HOME"] = str(runtime_home)
    return environment, runtime_home


def _running_in_external_codex_sandbox() -> bool:

    if not (os.environ.get("CODEX_SESSION_ID") and os.environ.get("CODEX_THREAD_ID")):
        return False
    try:
        mountinfo = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return False
    for line in mountinfo.splitlines():
        fields = line.split()
        if len(fields) > 5 and fields[4] == "/proc":
            return "ro" in fields[5].split(",")
    return False


class CodexExecutor(StageExecutorBase):

    display_name = "Codex"
    harness_name = "codex"
    stdout_stem = "agent_events"
    stdout_suffix = ".jsonl"
    stream_record_key = "events"
    transient_error_label = CAPACITY_ERROR_TEXT
    retry_prompt_suffix = (
        "\n\nThis is an automatic retry of the Codex child process after a "
        "transient model-capacity failure. Continue the same stage attempt, "
        "inspect and reuse its existing artifacts, and do not duplicate "
        "external work.\n"
    )

    def __init__(self, config: PipelineConfig):

        super().__init__(config)
        self._externally_sandboxed = False

    def harness_config(self, stage_id: str) -> dict[str, Any]:

        return self.config.codex

    def build_command(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        schema_ref: str,
        session_id: str | None,
        environment: dict[str, str],
    ) -> list[str]:

        command = [
            cfg["binary"],
            "exec",
            "--json",
            "-C",
            str(self.config.campaign_root),
            "--skip-git-repo-check",
            "--output-schema",
            schema_ref,
            "--output-last-message",
            str(paths.final_path),
        ]
        self._externally_sandboxed = _running_in_external_codex_sandbox()
        if self._externally_sandboxed:
            command.append("--dangerously-bypass-approvals-and-sandbox")
        elif cfg["approve_for_me"]:
            command.append("--approve-for-me")
        else:
            command.extend(["--sandbox", cfg["sandbox"]])
        if cfg.get("model"):
            command.extend(["--model", str(cfg["model"])])
        if cfg.get("profile"):
            command.extend(["--profile", str(cfg["profile"])])
        command.extend(cfg["extra_args"])
        command.append("-")
        return command

    def prepare_environment(self, cfg: dict[str, Any]) -> dict[str, str]:

        environment, _ = _isolated_codex_environment(self.config)
        return environment

    def invocation_extra(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        environment: dict[str, str],
    ) -> dict[str, Any]:

        return {
            "codex_home": str(self.config.iteration_root / ".pipeline" / "codex_home"),
            "external_sandbox_detected": self._externally_sandboxed,
        }

    def transient_markers(self, cfg: dict[str, Any]) -> tuple[str, ...]:

        return (CAPACITY_ERROR_TEXT,) + super().transient_markers(cfg)

    def before_retry(self, paths: AttemptPaths) -> None:

        paths.final_path.unlink(missing_ok=True)

    def session_identity(self, paths: AttemptPaths) -> str | None:

        return _thread_id_from_events(paths.stdout_path)

    def collect_output(
        self, paths: AttemptPaths, cfg: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:

        return self._read_final_output_file(paths)


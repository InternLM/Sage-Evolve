"""Template-method base class for agent CLI stage executors."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.core.redaction import redact_text
from src.core.stages import Stage
from src.core.state import atomic_write_json
from src.harness.contract import (
    OUTPUT_SCHEMA,
    AbortSignal,
    AgentResult,
)
from src.harness.process import Sidecar, run_child
from src.harness.prompt import build_prompt


@dataclass
class AttemptPaths:

    attempt_dir: Path
    context_path: Path
    schema_path: Path
    final_path: Path
    prompt_path: Path
    stdout_path: Path
    stderr_path: Path
    schema: dict[str, Any]
    prompt: str = ""


def _contains_any_marker(paths: tuple[Path, ...], markers: tuple[str, ...]) -> bool:

    if not markers:
        return False
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if any(marker in line for marker in markers):
                    return True
    return False


class StageExecutorBase:

    display_name = "agent"
    harness_name = "agent"
    stdout_stem = "agent_stdout"
    stdout_suffix = ".json"
    stderr_stem = "agent_stderr"
    stderr_suffix = ".log"
    stream_record_key = "stdout"
    transient_error_label = "transient error"
    retry_prompt_suffix = ""

    def __init__(self, config: PipelineConfig):

        self.config = config
        self._abort = AbortSignal()

    def request_abort(self) -> None:

        self._abort.request()


    def harness_config(self, stage_id: str) -> dict[str, Any]:

        raise NotImplementedError

    def build_command(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        schema_ref: str,
        session_id: str | None,
        environment: dict[str, str],
    ) -> list[str]:

        raise NotImplementedError

    def prepare_environment(self, cfg: dict[str, Any]) -> dict[str, str]:

        raise NotImplementedError

    def collect_output(
        self, paths: AttemptPaths, cfg: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:

        raise NotImplementedError


    def prepare_schema(self, paths: AttemptPaths, cfg: dict[str, Any]) -> str:

        return str(paths.schema_path)

    def prompt_suffix(self, paths: AttemptPaths, schema_ref: str) -> str:

        return ""

    def prompt_file_suffix(self, paths: AttemptPaths) -> str:

        schema_json = json.dumps(paths.schema, ensure_ascii=False, indent=2)
        return (
            "\n\nThis CLI cannot enforce a response schema, so deliver the structured "
            f"result as a file instead: write it to `{paths.final_path}` as a single "
            "JSON object conforming exactly to the schema below, and do so as your "
            "final action before ending the turn. The orchestrator reads only that "
            "file; chat prose is not a result.\n\n"
            f"```json\n{schema_json}\n```\n"
        )

    def new_session_id(self) -> str | None:

        return None

    def stdin_payload(self, prompt: str) -> str:

        return prompt

    def session_identity(self, paths: AttemptPaths) -> str | None:

        return None

    def invocation_extra(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        environment: dict[str, str],
    ) -> dict[str, Any]:

        return {}

    def transient_markers(self, cfg: dict[str, Any]) -> tuple[str, ...]:

        return tuple(cfg.get("retry_markers") or ())

    def before_retry(self, paths: AttemptPaths) -> None:
        pass

    def after_child(self, paths: AttemptPaths, session_id: str | None) -> None:
        pass

    def child_cwd(self) -> Path | None:

        return None

    def sidecar(self, paths: AttemptPaths, session_id: str | None) -> Sidecar | None:

        return None


    def _stream_paths(self, attempt_dir: Path, retry_index: int) -> tuple[Path, Path]:

        if retry_index == 0:
            return (
                attempt_dir / f"{self.stdout_stem}{self.stdout_suffix}",
                attempt_dir / f"{self.stderr_stem}{self.stderr_suffix}",
            )
        return (
            attempt_dir
            / f"{self.stdout_stem}.capacity_retry_{retry_index:03d}{self.stdout_suffix}",
            attempt_dir
            / f"{self.stderr_stem}.capacity_retry_{retry_index:03d}{self.stderr_suffix}",
        )

    def run(
        self,
        stage: Stage,
        context: dict[str, Any],
        attempt: int,
        recovery: bool,
    ) -> AgentResult:

        self._abort.clear()

        attempt_dir = (
            self.config.iteration_root
            / ".pipeline"
            / "stages"
            / stage.stage_id
            / f"attempt_{attempt:03d}"
        )
        attempt_dir.mkdir(parents=True, exist_ok=False)
        stdout_path, stderr_path = self._stream_paths(attempt_dir, 0)
        paths = AttemptPaths(
            attempt_dir=attempt_dir,
            context_path=attempt_dir / "context.json",
            schema_path=attempt_dir / "output_schema.json",
            final_path=attempt_dir / "final_output.json",
            prompt_path=attempt_dir / "prompt.txt",
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            schema=OUTPUT_SCHEMA,
        )
        atomic_write_json(paths.context_path, context)
        atomic_write_json(paths.schema_path, OUTPUT_SCHEMA)

        cfg = self.harness_config(stage.stage_id)
        schema_ref = self.prepare_schema(paths, cfg)
        prompt = build_prompt(
            self.config, stage, paths.context_path, recovery
        ) + self.prompt_suffix(paths, schema_ref)
        paths.prompt_path.write_text(prompt, encoding="utf-8")
        paths.prompt = prompt

        try:
            environment = self.prepare_environment(cfg)
        except OSError as exc:
            return AgentResult(
                -1,
                None,
                attempt_dir,
                None,
                f"could not start {self.display_name}: {exc}",
            )
        environment.update(self.config.stage_runtime_env(stage.stage_id))

        session_id = self.new_session_id()
        command = self.build_command(paths, cfg, schema_ref, session_id, environment)
        timeout_seconds = cfg["stage_timeout_seconds"]
        cwd = self.child_cwd()

        invocation: dict[str, Any] = {
            "harness": self.harness_name,
            "command": command,
            "cwd": str(cwd if cwd is not None else self.config.campaign_root),
            "timeout_seconds": timeout_seconds,
            "capacity_retry_attempts": cfg["capacity_retry_attempts"],
            "capacity_retry_backoff_seconds": cfg["capacity_retry_backoff_seconds"],
        }
        invocation.update(self.invocation_extra(paths, cfg, environment))
        atomic_write_json(attempt_dir / "invocation.json", invocation)

        return_code, timed_out, start_error = run_child(
            command,
            self.stdin_payload(prompt),
            environment,
            paths.stdout_path,
            paths.stderr_path,
            timeout_seconds,
            cwd=cwd,
            abort=self._abort,
            sidecar=self.sidecar(paths, session_id),
            start_error_label=self.display_name,
        )
        self.after_child(paths, session_id)
        if start_error is not None:
            return AgentResult(return_code, None, attempt_dir, None, start_error)

        markers = self.transient_markers(cfg)
        history_path = attempt_dir / "capacity_retry_history.json"
        capacity_history: list[dict[str, Any]] = []
        process_attempt = 1
        while not timed_out and _contains_any_marker(
            (paths.stdout_path, paths.stderr_path), markers
        ):
            will_retry = process_attempt < cfg["capacity_retry_attempts"]
            capacity_history.append(
                {
                    "process_attempt": process_attempt,
                    "return_code": return_code,
                    self.stream_record_key: paths.stdout_path.name,
                    "stderr": paths.stderr_path.name,
                    "will_retry": will_retry,
                }
            )
            if not will_retry:
                atomic_write_json(
                    history_path,
                    {
                        "error": self.transient_error_label,
                        "max_process_attempts": cfg["capacity_retry_attempts"],
                        "attempts": capacity_history,
                    },
                )
                return AgentResult(
                    return_code,
                    None,
                    attempt_dir,
                    self.session_identity(paths),
                    f"{self.display_name} capacity retries exhausted after "
                    f"{process_attempt} process attempts",
                )

            if cfg["capacity_retry_backoff_seconds"]:
                time.sleep(cfg["capacity_retry_backoff_seconds"])
            process_attempt += 1
            paths.stdout_path, paths.stderr_path = self._stream_paths(
                attempt_dir, process_attempt - 1
            )
            self.before_retry(paths)
            retry_prompt = prompt + self.retry_prompt_suffix
            paths.prompt = retry_prompt
            session_id = self.new_session_id()
            command = self.build_command(
                paths, cfg, schema_ref, session_id, environment
            )
            return_code, timed_out, start_error = run_child(
                command,
                self.stdin_payload(retry_prompt),
                environment,
                paths.stdout_path,
                paths.stderr_path,
                timeout_seconds,
                cwd=cwd,
                abort=self._abort,
                sidecar=self.sidecar(paths, session_id),
                start_error_label=self.display_name,
            )
            self.after_child(paths, session_id)
            if start_error is not None:
                return AgentResult(return_code, None, attempt_dir, None, start_error)

        if capacity_history:
            atomic_write_json(
                history_path,
                {
                    "error": self.transient_error_label,
                    "max_process_attempts": cfg["capacity_retry_attempts"],
                    "attempts": capacity_history,
                    "successful_process_attempt": process_attempt,
                },
            )

        identity = self.session_identity(paths)
        if timed_out:
            return AgentResult(
                return_code,
                None,
                attempt_dir,
                identity,
                f"{self.display_name} stage timed out after {timeout_seconds} seconds",
            )
        output, error, failure_class_hint = self.collect_output(paths, cfg)
        if error is not None:
            return AgentResult(
                return_code,
                None,
                attempt_dir,
                identity,
                error,
                failure_class_hint=failure_class_hint,
            )
        assert output is not None
        return AgentResult(return_code, output, attempt_dir, identity)


    def run_oneshot(
        self,
        prompt: str,
        schema: dict[str, Any],
        work_dir: Path,
        *,
        timeout_seconds: int | None = None,
        model: str | None = None,
    ) -> AgentResult:

        self._abort.clear()
        work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path, stderr_path = self._stream_paths(work_dir, 0)
        paths = AttemptPaths(
            attempt_dir=work_dir,
            context_path=work_dir / "context.json",
            schema_path=work_dir / "output_schema.json",
            final_path=work_dir / "final_output.json",
            prompt_path=work_dir / "prompt.txt",
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            schema=schema,
        )
        atomic_write_json(paths.schema_path, schema)

        cfg = dict(self.harness_config(""))
        if model:
            cfg["model"] = model
        if timeout_seconds:
            cfg["stage_timeout_seconds"] = int(timeout_seconds)

        schema_ref = self.prepare_schema(paths, cfg)
        full_prompt = prompt + self.prompt_suffix(paths, schema_ref)
        paths.prompt_path.write_text(full_prompt, encoding="utf-8")
        paths.prompt = full_prompt

        try:
            environment = self.prepare_environment(cfg)
        except OSError as exc:
            return AgentResult(
                -1,
                None,
                work_dir,
                None,
                f"could not start {self.display_name}: {exc}",
            )

        session_id = self.new_session_id()
        command = self.build_command(paths, cfg, schema_ref, session_id, environment)
        timeout = int(cfg["stage_timeout_seconds"])
        cwd = self.child_cwd()
        atomic_write_json(
            work_dir / "invocation.json",
            {
                "harness": self.harness_name,
                "mode": "oneshot",
                "command": command,
                "cwd": str(cwd if cwd is not None else self.config.campaign_root),
                "timeout_seconds": timeout,
                **self.invocation_extra(paths, cfg, environment),
            },
        )

        return_code, timed_out, start_error = run_child(
            command,
            self.stdin_payload(full_prompt),
            environment,
            paths.stdout_path,
            paths.stderr_path,
            timeout,
            cwd=cwd,
            abort=self._abort,
            start_error_label=self.display_name,
        )
        identity = self.session_identity(paths)
        if start_error is not None:
            return AgentResult(return_code, None, work_dir, identity, start_error)
        if timed_out:
            return AgentResult(
                return_code,
                None,
                work_dir,
                identity,
                f"{self.display_name} timed out after {timeout} seconds",
            )
        output, error, failure_class_hint = self.collect_output(paths, cfg)
        if error is not None:
            return AgentResult(
                return_code,
                None,
                work_dir,
                identity,
                error,
                failure_class_hint=failure_class_hint,
            )
        return AgentResult(return_code, output, work_dir, identity)


    def _finalize_output(
        self, paths: AttemptPaths, output: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:

        redacted = redact_text(json.dumps(output, ensure_ascii=False, indent=2))
        paths.final_path.write_text(redacted, encoding="utf-8")
        try:
            parsed = json.loads(redacted)
        except json.JSONDecodeError as exc:
            return None, f"invalid final JSON: {exc}", None
        if not isinstance(parsed, dict):
            return None, "final output is not an object", None
        return parsed, None, None

    def _read_final_output_file(
        self, paths: AttemptPaths
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:

        if not paths.final_path.exists():
            return (
                None,
                f"{self.display_name} did not write a final structured output",
                None,
            )
        redacted = redact_text(
            paths.final_path.read_text(encoding="utf-8", errors="replace")
        )
        paths.final_path.write_text(redacted, encoding="utf-8")
        try:
            output = json.loads(redacted)
        except json.JSONDecodeError as exc:
            return None, f"invalid final JSON: {exc}", None
        if not isinstance(output, dict):
            return None, "final output is not an object", None
        return output, None, None

    @staticmethod
    def _random_session_id() -> str:

        return str(uuid.uuid4())

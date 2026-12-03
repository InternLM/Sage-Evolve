"""Claude Code CLI harness adapter."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.harness.contract import (
    OUTPUT_SCHEMA,
    AbortSignal,
    AgentResult,
    inline_output_schema,
    strip_schema_ref,
)
from src.harness.executor import AttemptPaths, StageExecutorBase
from src.harness.process import Sidecar, run_child
from src.harness.prompt import build_prompt


CAPACITY_ERROR_MARKERS = ("overloaded_error", "Overloaded", "\"type\":\"overloaded\"")

TRANSIENT_PROXY_ERROR_MARKERS = (
    "prompt-caching-scope",
    "All connection attempts failed",
)

SELF_HOSTED_BASE_URL_ENV = "SFT_AGENT_BASE_URL"
SELF_HOSTED_MODEL_ENV = "SFT_AGENT_MODEL"
SELF_HOSTED_AUTH_TOKEN_ENV = "SFT_AGENT_AUTH_TOKEN"
SELF_HOSTED_PLACEHOLDER_TOKEN = "self-hosted"
_PINNED_MODEL_MARKER = "_SFT_SELF_HOSTED_MODEL"

NESTED_SESSION_ENV_PREFIXES = ("CLAUDE_CODE_", "CLAUDE_AGENT")
NESTED_SESSION_ENV_KEYS = frozenset(
    {
        "CLAUDECODE",
        "CLAUDE_PID",
        "CLAUDE_JOB_DIR",
        "CLAUDE_EFFORT",
        "CLAUDE_AGENTS_SELECT",
        "AI_AGENT",
    }
)


def self_hosted_endpoint(claude_cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:

    cfg = claude_cfg or {}
    if cfg:
        if not cfg.get("base_url"):
            return None
        base_url = str(cfg["base_url"])
        model = cfg.get("model")
        token_env = cfg.get("auth_token_env")
        token = os.environ.get(str(token_env)) if token_env else None
        small_fast_model = cfg.get("small_fast_model") or model
        extra_env = dict(cfg.get("env") or {})
    else:
        base_url = os.environ.get(SELF_HOSTED_BASE_URL_ENV) or ""
        if not base_url:
            return None
        model = os.environ.get(SELF_HOSTED_MODEL_ENV)
        token = None
        small_fast_model = model
        extra_env = {}
    if not model:
        raise ValueError(
            f"self-hosted endpoint {base_url} configured without a model name "
            f"(set claude_code.model or {SELF_HOSTED_MODEL_ENV})"
        )
    return {
        "base_url": base_url,
        "model": str(model),
        "small_fast_model": str(small_fast_model),
        "auth_token": token
        or os.environ.get(SELF_HOSTED_AUTH_TOKEN_ENV)
        or SELF_HOSTED_PLACEHOLDER_TOKEN,
        "env": extra_env,
    }


def _sanitized_child_environment(claude_cfg: dict[str, Any] | None = None) -> dict[str, str]:

    environment = os.environ.copy()
    environment.pop(_PINNED_MODEL_MARKER, None)
    for key in list(environment):
        if key in NESTED_SESSION_ENV_KEYS or key.startswith(NESTED_SESSION_ENV_PREFIXES):
            environment.pop(key, None)
    environment.setdefault("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1")
    endpoint = self_hosted_endpoint(claude_cfg)
    if endpoint is not None:
        model = endpoint["model"]
        small_fast_model = endpoint["small_fast_model"]
        environment.pop("ANTHROPIC_API_KEY", None)
        environment.update(
            {
                "ANTHROPIC_BASE_URL": endpoint["base_url"],
                "ANTHROPIC_AUTH_TOKEN": endpoint["auth_token"],
                "ANTHROPIC_MODEL": model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": small_fast_model,
                "ANTHROPIC_SMALL_FAST_MODEL": small_fast_model,
                "CLAUDE_CODE_SUBAGENT_MODEL": model,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                _PINNED_MODEL_MARKER: model,
            }
        )
        environment.update(endpoint["env"])
    return environment


def _pin_model_flag(command: list[str], environment: dict[str, str]) -> list[str]:

    model = environment.get(_PINNED_MODEL_MARKER)
    if not model:
        return command
    pinned = list(command)
    for index, token in enumerate(pinned[:-1]):
        if token == "--model":
            pinned[index + 1] = model
            return pinned
    return pinned + ["--model", model]


def _claude_output_schema() -> dict[str, Any]:

    return inline_output_schema()


def _session_id_from_envelope(envelope: dict[str, Any] | None) -> str | None:

    if not isinstance(envelope, dict):
        return None
    session_id = envelope.get("session_id")
    return session_id if isinstance(session_id, str) else None


def _live_transcript_path(session_id: str | None) -> Path | None:

    if not session_id:
        return None
    try:
        projects_root = Path.home() / ".claude" / "projects"
        matches = sorted(projects_root.glob(f"*/{session_id}.jsonl"))
    except OSError:
        return None
    return matches[0] if matches else None


def _mirror_transcript_live(
    session_id: str, attempt_dir: Path, stop_event: threading.Event
) -> None:

    dest = attempt_dir / "agent_transcript.jsonl"
    copied = 0

    def _sync_once() -> None:
        nonlocal copied
        src = _live_transcript_path(session_id)
        if src is None:
            return
        try:
            if src.stat().st_size <= copied:
                return
            with src.open("rb") as handle:
                handle.seek(copied)
                chunk = handle.read()
            boundary = chunk.rfind(b"\n")
            if boundary == -1:
                return
            chunk = chunk[: boundary + 1]
            with dest.open("ab" if copied else "wb") as out:
                out.write(chunk)
            copied += len(chunk)
        except OSError:
            return

    while not stop_event.wait(1.5):
        _sync_once()
    _sync_once()


def _capture_agent_transcript(session_id: str | None, attempt_dir: Path) -> None:

    source = _live_transcript_path(session_id)
    if source is None:
        return
    try:
        shutil.copyfile(source, attempt_dir / "agent_transcript.jsonl")
    except OSError:
        return


def _final_turn_truncated(attempt_dir: Path) -> bool:

    transcript = attempt_dir / "agent_transcript.jsonl"
    if not transcript.is_file():
        return False
    last_assistant: dict[str, Any] | None = None
    try:
        with transcript.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "assistant":
                    last_assistant = event
    except OSError:
        return False
    if not isinstance(last_assistant, dict):
        return False
    message = last_assistant.get("message")
    if not isinstance(message, dict):
        return False
    return message.get("stop_reason") is None


def _parse_result_envelope(stdout_text: str) -> tuple[dict[str, Any] | None, str | None]:

    stripped = stdout_text.strip()
    if not stripped:
        return None, "Claude Code produced no stdout envelope"
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed, None
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, None
    return None, "Claude Code stdout did not contain a JSON result envelope"


def _structured_output_from_envelope(
    envelope: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:

    if envelope.get("is_error"):
        subtype = envelope.get("subtype") or envelope.get("type") or "error"
        return None, f"Claude Code reported an error result ({subtype})"
    result = envelope.get("result")
    if isinstance(result, dict):
        return result, None
    if isinstance(result, str):
        text = result.strip()
        if not text:
            return None, "Claude Code returned an empty result field"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            looks_like_json = text[:1] in "{["
            preview = text if len(text) <= 800 else text[:800] + "…(truncated)"
            if looks_like_json:
                return None, (
                    "Claude Code result field starts like JSON but failed to parse "
                    f"({exc}); raw result: {preview}"
                )
            return None, (
                "Claude Code ended its turn with a natural-language message instead "
                "of the required structured contract output (no JSON was produced); "
                f"agent's final message: {preview}"
            )
        if not isinstance(parsed, dict):
            return None, "Claude Code result is not a JSON object"
        return parsed, None
    return None, "Claude Code result envelope is missing a structured result"


def _run_claude_child(
    command: list[str],
    prompt: str,
    environment: dict[str, str],
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    timeout_seconds: int,
    *,
    session_id: str | None = None,
    attempt_dir: Path | None = None,
    abort: "AbortSignal | None" = None,
) -> tuple[int, bool, str | None]:

    command = _pin_model_flag(command, environment)
    mirror: Sidecar | None = None
    if session_id and attempt_dir is not None:
        mirror_session_id = session_id
        mirror_attempt_dir = attempt_dir

        def mirror(stop_event: threading.Event) -> None:
            _mirror_transcript_live(mirror_session_id, mirror_attempt_dir, stop_event)

    return run_child(
        command,
        prompt,
        environment,
        stdout_path,
        stderr_path,
        timeout_seconds,
        cwd=cwd,
        abort=abort,
        sidecar=mirror,
        start_error_label="Claude Code",
    )


class ClaudeCodeExecutor(StageExecutorBase):

    display_name = "Claude Code"
    harness_name = "claude_code"
    stdout_stem = "agent_stdout"
    stdout_suffix = ".json"
    stream_record_key = "stdout"
    transient_error_label = "transient model-overload or proxy error"
    retry_prompt_suffix = (
        "\n\nThis is an automatic retry of the Claude Code child process "
        "after a transient model-overload or proxy error. Continue the same "
        "stage attempt, inspect and reuse its existing artifacts, and do not "
        "duplicate external work.\n"
    )

    def harness_config(self, stage_id: str) -> dict[str, Any]:

        return self.config.claude_code_for_stage(stage_id)

    def prepare_schema(self, paths: AttemptPaths, cfg: dict[str, Any]) -> str:

        return json.dumps(strip_schema_ref(paths.schema))

    def new_session_id(self) -> str | None:

        return self._random_session_id()

    def child_cwd(self) -> Path | None:

        return self.config.campaign_root

    def build_command(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        schema_ref: str,
        session_id: str | None,
        environment: dict[str, str],
    ) -> list[str]:

        assert session_id is not None
        command = [
            cfg["binary"],
            "-p",
            "--session-id",
            session_id,
            "--output-format",
            "json",
            "--json-schema",
            schema_ref,
            "--permission-mode",
            cfg["permission_mode"],
            "--add-dir",
            str(self.config.campaign_root),
        ]
        for extra_dir in cfg["add_dirs"]:
            command.extend(["--add-dir", extra_dir])
        if cfg.get("model"):
            command.extend(["--model", str(cfg["model"])])
        if cfg.get("settings"):
            command.extend(["--settings", str(cfg["settings"])])
        command.extend(cfg["extra_args"])
        return _pin_model_flag(command, environment)

    def prepare_environment(self, cfg: dict[str, Any]) -> dict[str, str]:

        return _sanitized_child_environment(cfg)

    def invocation_extra(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        environment: dict[str, str],
    ) -> dict[str, Any]:

        endpoint = self_hosted_endpoint(cfg)
        return {
            "permission_mode": cfg["permission_mode"],
            "endpoint": (
                {"base_url": endpoint["base_url"], "model": endpoint["model"]}
                if endpoint is not None
                else "anthropic"
            ),
        }

    def transient_markers(self, cfg: dict[str, Any]) -> tuple[str, ...]:

        return (
            CAPACITY_ERROR_MARKERS
            + TRANSIENT_PROXY_ERROR_MARKERS
            + super().transient_markers(cfg)
        )

    def sidecar(self, paths: AttemptPaths, session_id: str | None) -> Sidecar | None:

        if not session_id:
            return None
        mirror_session_id = session_id
        attempt_dir = paths.attempt_dir

        def mirror(stop_event: threading.Event) -> None:
            _mirror_transcript_live(mirror_session_id, attempt_dir, stop_event)

        return mirror

    def after_child(self, paths: AttemptPaths, session_id: str | None) -> None:

        _capture_agent_transcript(session_id, paths.attempt_dir)

    def session_identity(self, paths: AttemptPaths) -> str | None:

        envelope, _ = _parse_result_envelope(self._stdout_text(paths))
        return _session_id_from_envelope(envelope)

    @staticmethod
    def _stdout_text(paths: AttemptPaths) -> str:

        if not paths.stdout_path.exists():
            return ""
        return paths.stdout_path.read_text(encoding="utf-8", errors="replace")

    def collect_output(
        self, paths: AttemptPaths, cfg: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:

        envelope, envelope_error = _parse_result_envelope(self._stdout_text(paths))
        if envelope_error is not None:
            return None, envelope_error, None
        assert envelope is not None
        output, output_error = _structured_output_from_envelope(envelope)
        if output_error is not None:
            if _final_turn_truncated(paths.attempt_dir):
                return (
                    None,
                    "Claude Code response stream was interrupted before the agent "
                    "could emit the structured contract output (final assistant turn "
                    f"has no stop_reason); no JSON was produced. Detail: {output_error}",
                    "infrastructure",
                )
            return None, output_error, None
        assert output is not None
        return self._finalize_output(paths, output)

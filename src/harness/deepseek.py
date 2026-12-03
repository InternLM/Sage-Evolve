"""DeepSeek Harness (dsh) CLI adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.harness.executor import AttemptPaths, StageExecutorBase


class DeepSeekExecutor(StageExecutorBase):

    display_name = "DeepSeek Harness"
    harness_name = "deepseek"
    stdout_stem = "agent_stdout"
    stdout_suffix = ".txt"

    def __init__(self, config: PipelineConfig):

        super().__init__(config)
        self._session_id: str | None = None

    def harness_config(self, stage_id: str) -> dict[str, Any]:

        return self.config.harness_configs["deepseek"]

    def new_session_id(self) -> str | None:

        self._session_id = self._random_session_id()
        return self._session_id

    def session_identity(self, paths: AttemptPaths) -> str | None:

        return self._session_id

    def child_cwd(self) -> Path | None:

        return self.config.campaign_root

    def prepare_schema(self, paths: AttemptPaths, cfg: dict[str, Any]) -> str:

        return ""

    def prompt_suffix(self, paths: AttemptPaths, schema_ref: str) -> str:

        return self.prompt_file_suffix(paths)

    def stdin_payload(self, prompt: str) -> str:

        return ""

    def build_command(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        schema_ref: str,
        session_id: str | None,
        environment: dict[str, str],
    ) -> list[str]:

        command = [cfg["binary"], "--profile", str(cfg["profile"])]
        for patch in cfg["patches"]:
            command.extend(["--patch", str(patch)])
        command.extend(cfg["extra_args"])
        command.append(paths.prompt)
        return command

    def prepare_environment(self, cfg: dict[str, Any]) -> dict[str, str]:

        environment = os.environ.copy()
        environment.update(cfg["env"])
        return environment

    def invocation_extra(
        self,
        paths: AttemptPaths,
        cfg: dict[str, Any],
        environment: dict[str, str],
    ) -> dict[str, Any]:

        return {
            "schema_delivery": "prompt_file",
            "session_id": self._session_id,
            "profile": cfg["profile"],
            "patches": list(cfg["patches"]),
            "model_source": "profile.agentDefaultModel",
            "ignored_model_override": cfg.get("model"),
        }

    def before_retry(self, paths: AttemptPaths) -> None:

        paths.final_path.unlink(missing_ok=True)

    def collect_output(
        self, paths: AttemptPaths, cfg: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:

        return self._read_final_output_file(paths)

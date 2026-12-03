"""Backend-agnostic stage executor protocol."""

from __future__ import annotations

from typing import Protocol

from src.core.config import PipelineConfig
from src.core.stages import Stage
from src.harness.contract import AgentResult
from src.harness.registry import build_executor as _build_executor
from src.harness.registry import build_executor_for, harness_names


__all__ = [
    "AgentResult",
    "StageExecutor",
    "build_executor",
    "build_executor_for",
    "harness_names",
]


class StageExecutor(Protocol):

    def run(
        self,
        stage: Stage,
        context: dict,
        attempt: int,
        recovery: bool,
    ) -> AgentResult:
        ...

    def request_abort(self) -> None:
        ...


def build_executor(config: PipelineConfig) -> StageExecutor:

    return _build_executor(config)

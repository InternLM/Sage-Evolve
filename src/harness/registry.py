"""Agent harness registry mapping backend names to executor classes."""

from __future__ import annotations

from src.core.config import HARNESSES, PipelineConfig
from src.harness.claude_code import ClaudeCodeExecutor
from src.harness.codex import CodexExecutor
from src.harness.deepseek import DeepSeekExecutor
from src.harness.executor import StageExecutorBase
from src.harness.opencode import OpenCodeExecutor


_EXECUTORS: dict[str, type[StageExecutorBase]] = {
    "codex": CodexExecutor,
    "claude_code": ClaudeCodeExecutor,
    "deepseek": DeepSeekExecutor,
    "opencode": OpenCodeExecutor,
}


def harness_names() -> frozenset[str]:

    return frozenset(_EXECUTORS)


def build_executor_for(name: str, config: PipelineConfig) -> StageExecutorBase:

    try:
        executor_class = _EXECUTORS[name]
    except KeyError:
        known = ", ".join(sorted(_EXECUTORS))
        raise ValueError(f"unknown harness {name!r} (known: {known})") from None
    return executor_class(config)


def build_executor(config: PipelineConfig) -> StageExecutorBase:

    return build_executor_for(config.harness, config)


if harness_names() != HARNESSES:
    raise AssertionError(
        "harness registry drifted from config.HARNESSES: "
        f"registry-only={sorted(harness_names() - HARNESSES)}, "
        f"config-only={sorted(HARNESSES - harness_names())}"
    )

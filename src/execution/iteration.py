"""Next-iteration campaign config materialization from evaluated results."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.core.state import atomic_write_json
from src.execution.amendment import enforce_whitelist_and_merge
from src.execution.engine import PLAN_SKIP_SUMMARY


class IterationAdvanceError(RuntimeError):
    pass


def iteration_number(iteration_id: str) -> int:
    match = re.search(r"(\d+)$", iteration_id)
    if match is None:
        raise IterationAdvanceError(
            f"iteration.id must end in digits for auto-advance: {iteration_id!r}"
        )
    return int(match.group(1))


def _next_identifier(value: str) -> tuple[str, int]:
    match = re.fullmatch(r"(.*?)(\d+)", value)
    if match is None:
        raise IterationAdvanceError(
            f"iteration.id must end in digits for auto-advance: {value!r}"
        )
    prefix, digits = match.groups()
    number = int(digits) + 1
    return f"{prefix}{number:0{len(digits)}d}", number


def _required_output(state: dict[str, Any], stage_id: str, name: str) -> str:
    stage = state["stages"][stage_id]
    if stage.get("status") != "succeeded":
        raise IterationAdvanceError(f"{stage_id} is not succeeded")
    value = stage.get("outputs", {}).get(name)
    if not isinstance(value, str) or not Path(value).exists():
        raise IterationAdvanceError(f"missing completed output {stage_id}.{name}")
    return str(Path(value).resolve())


def _carry_forward_output(
    config: PipelineConfig,
    state: dict[str, Any],
    stage_id: str,
    name: str,
    baseline_key: str,
) -> str:

    stage = state["stages"].get(stage_id, {})
    status = stage.get("status")
    if status == "succeeded":
        return _required_output(state, stage_id, name)
    if status == "skipped" and stage.get("summary") == PLAN_SKIP_SUMMARY:
        inherited = config.raw.get("baseline", {}).get(baseline_key)
        if not isinstance(inherited, str) or not Path(inherited).exists():
            raise IterationAdvanceError(
                f"cannot carry forward {stage_id}.{name}: parent baseline."
                f"{baseline_key} is missing or not on disk"
            )
        return str(Path(inherited).resolve())
    raise IterationAdvanceError(f"{stage_id} is not succeeded")


def _replace_iteration_token(value: Any, old_id: str, next_id: str) -> Any:
    if isinstance(value, str):
        return value.replace(old_id, next_id)
    return value


def materialize_next_config(
    config: PipelineConfig,
    state: dict[str, Any],
    *,
    max_iterations: int,
    skills_root: Path | None = None,
    amendment: dict[str, Any] | None = None,
) -> Path | None:

    next_id, next_number = _next_identifier(config.iteration_id)
    if next_number > max_iterations:
        return None
    if config.primary_eval_stage is None:
        raise IterationAdvanceError(
            "cannot advance: no primary evaluation stage is enabled for this iteration"
        )
    eval_record = _carry_forward_output(
        config, state, config.primary_eval_stage, "eval_record", "eval_record"
    )
    checkpoint = _carry_forward_output(
        config, state, "sft_runner", "final_checkpoint", "checkpoint"
    )

    raw = copy.deepcopy(config.raw)
    pipeline = raw.setdefault("pipeline", {})
    enabled = pipeline.get("enabled_stages")
    if isinstance(enabled, list):
        pipeline["enabled_stages"] = [
            stage_id for stage_id in enabled if stage_id != "train_monitor"
        ]
    stages = raw.get("stages")
    if isinstance(stages, dict):
        legacy = stages.pop("train_monitor", None)
        if isinstance(legacy, dict) and legacy.get("instructions"):
            runner = stages.setdefault("sft_runner", {})
            current = runner.get("instructions", "")
            runner["instructions"] = "\n\n".join(
                part for part in (current, legacy["instructions"]) if part
            )
    if amendment:
        raw, _ = enforce_whitelist_and_merge(raw, amendment)
    old_iteration = raw["iteration"]
    old_experiment_id = old_iteration.get("experiment_id")
    if not isinstance(old_experiment_id, str) or not old_experiment_id:
        raise IterationAdvanceError("iteration.experiment_id must be non-empty")
    next_experiment_id = (
        old_experiment_id.replace(config.iteration_id, next_id)
        if config.iteration_id in old_experiment_id
        else f"{old_experiment_id}-{next_id}"
    )

    raw["campaign_root"] = str(config.campaign_root)
    raw["skills_root"] = str((skills_root or config.skills_root).resolve())
    raw["baseline"]["experiment_id"] = old_experiment_id
    raw["baseline"]["checkpoint"] = checkpoint
    raw["baseline"]["eval_record"] = eval_record
    raw["baseline"].pop("result", None)
    old_iteration.update(
        {
            "id": next_id,
            "experiment_id": next_experiment_id,
            "parent_experiment_id": old_experiment_id,
            "relation": "child",
            "hypothesis": (
                f"Select the next falsifiable hypothesis from {config.iteration_id} "
                "evaluation evidence before changing the data recipe."
            ),
            "change_summary": (
                f"Auto-generated handoff from {config.iteration_id}; the planning stage "
                "must freeze the next evidence-backed data-only change."
            ),
            "changed_variables": ["incremental_public_data_recipe"],
        }
    )
    inputs = raw.get("inputs", {})
    inputs["parent_checkpoint"] = checkpoint
    for key in ("eval_version", "eval_model_name"):
        if key in inputs:
            inputs[key] = _replace_iteration_token(
                inputs[key], config.iteration_id, next_id
            )

    config_dir = config.campaign_root / "configs"
    next_path = config_dir / f"campaign_{next_id}.json"
    if next_path.exists():
        import json

        if json.loads(next_path.read_text(encoding="utf-8")) != raw:
            raise IterationAdvanceError(
                f"next iteration config already exists with different content: {next_path}"
            )
        return next_path
    atomic_write_json(next_path, raw)
    return next_path

"""Backend-agnostic stage agent prompt builder."""

from __future__ import annotations

from pathlib import Path

from src.core.config import PipelineConfig
from src.core.stages import Stage


def build_prompt(
    config: PipelineConfig,
    stage: Stage,
    context_path: Path,
    recovery: bool,
) -> str:

    skills = " and ".join(f"${name}" for name in config.stage_skills(stage))
    required = ", ".join(stage.required_outputs) or "none"
    scopes = ", ".join(stage.allowed_output_scopes)
    custom = config.stage_config(stage.stage_id).get("instructions", "").strip()
    if stage.stage_id == "sft_runner":
        external_state_text = (
            "For sft_runner specifically, launch at most one local bash training run via "
            "launch_oss_sft.sh. Once a uniquely identified run is launched and train_submission "
            "plus frozen_train_config are materialized, return `waiting` with exactly those two "
            "outputs while the training process runs in the background. Never monitor training, "
            "rewrite the launch script, or launch a replacement from a recovery attempt. The "
            "engine-owned lightweight train monitor will poll the frozen process identity and "
            "exit_code file, update train_status.json, validate the final checkpoint, and release "
            "evaluation only after true completion. Never return waiting before train_submission "
            "and frozen_train_config exist."
        )
    else:
        external_state_text = (
            "A healthy external task that is still queued or running is `waiting`, not "
            "`failed`; preserve its exact identity so a later pipeline resume can continue."
        )
    recovery_text = (
        "This is a recovery attempt. Inspect prior stage attempts and authoritative external state before taking action; do not duplicate jobs, deployments, downloads, or experiment nodes."
        if recovery
        else "This is the first attempt for this stage."
    )
    custom_text = custom if custom else "No stage-specific override was supplied."
    return f"""You are the execution agent for one stage of an auditable training self-evolution pipeline.

Stage: {stage.stage_id}
Purpose: {stage.purpose}
Primary skill(s): {skills}
Cross-cutting skill: $iteration-logger
Context file: {context_path}
Required successful output names: {required}
Allowed required-output scopes: {scopes}

Explicitly load and follow {skills} and $iteration-logger. Read the context file before acting. Work only on this stage and use upstream outputs rather than rediscovering them. Keep scientific artifacts under the iteration root in the context; only campaign-wide logger and experiment-memory ledgers belong in the campaign `logs/` and `memory/` directories. Treat source data, frozen configs, manifests, checkpoints, and ledgers as immutable. Never print credentials or write credential values into pipeline artifacts.

{recovery_text}

Stage-specific instructions:
{custom_text}

Before long actions and after material status changes, record facts with $iteration-logger. Reconcile scheduler/API claims against iteration-owned files. {external_state_text} Missing required input or permission is `blocked`. Do not claim `succeeded` until every required output is an existing file or directory in its allowed scope. For `waiting`, keep `outputs` empty and list partial evidence only under `artifacts`; required outputs are published only at terminal success. Return paths as absolute paths or paths relative to the campaign root. Do not use chat prose as an artifact.

Your final response must conform exactly to the supplied JSON schema. For a successful or agent-skipped result, `outputs` must contain exactly one unique name/path object for every required output and no other names. Put iteration-owned evidence plus campaign `logs/` and `memory/` evidence in `artifacts`; external inputs and canonical skill sources must be referenced through an owned manifest, hash, or change record instead of listed directly. Use `failure_class=none` for succeeded, waiting, or skipped results.
Check the response before finishing. `outputs` is an array of objects with string `name` and `path` fields. `artifacts` and `next_actions` are arrays of strings. `metrics` is an array of objects with string `name` and `value` fields, such as `{{"name":"records_accepted","value":"1"}}`. Use `[]` for any empty array.
Campaign-root infrastructure files outside `logs/` and `memory/` must not be listed directly in `artifacts`; reference their evidence through an iteration-owned report or manifest instead.
"""

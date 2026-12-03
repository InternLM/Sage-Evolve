"""Canonical stage graph and cross-iteration artifact contracts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:

    stage_id: str
    phase: str
    skills: tuple[str, ...]
    dependencies: tuple[str, ...]
    required_outputs: tuple[str, ...]
    purpose: str
    allow_agent_skip: bool = False
    allowed_output_scopes: tuple[str, ...] = ("iteration",)
    routable: bool = False


STAGES: tuple[Stage, ...] = (
    Stage(
        "evaluation_results_analyzer",
        "analysis",
        ("evaluation-results-analyzer",),
        (),
        ("analysis_report", "next_iteration_hypothesis"),
        "Analyze the evaluation handed off by the previous iteration and propose one evidence-backed next hypothesis.",
    ),
    Stage(
        "experiment_memory_update",
        "analysis",
        ("experiment-memory",),
        ("evaluation_results_analyzer",),
        ("experiment_tree", "memory_index"),
        "Finalize the evaluated experiment and distill evidence-backed observations, decisions, and open questions before selecting the next data strategy.",
        allowed_output_scopes=("iteration", "campaign_memory"),
    ),
    Stage(
        "experiment_plan",
        "planning",
        ("experiment-plan", "experiment-memory"),
        ("experiment_memory_update",),
        ("iteration_plan",),
        "Read the updated campaign memory, establish the next child experiment node, and freeze the smallest testable iteration plan.",
    ),
    Stage(
        "new_data_public_ingestion",
        "data",
        ("new-data-public-ingestion",),
        ("experiment_memory_update", "experiment_plan"),
        ("dataset", "target_spec", "ingestion_report"),
        "Execute public-data ingestion selected from the updated experiment memory, using an explicitly configured rollout service when needed.",
        allow_agent_skip=True,
        routable=True,
    ),
    Stage(
        "sft_data_validator",
        "validation",
        ("sft-data-validator",),
        ("new_data_public_ingestion",),
        ("data_recipe", "validation_record"),
        "Assemble the accepted public-ingestion dataset into an immutable recipe and apply the blocking full-data schema gate.",
        routable=True,
    ),
    Stage(
        "sft_runner",
        "training",
        ("oss-sft-runner",),
        ("sft_data_validator",),
        ("train_submission", "frozen_train_config", "train_status", "final_checkpoint"),
        "Freeze and launch exactly one training run via bash; the engine-owned lightweight train monitor tracks it through completion and validates the final HF checkpoint.",
        routable=True,
    ),
    Stage(
        "self_eval_runner",
        "evaluation",
        ("oss-eval-runner",),
        ("sft_runner",),
        ("eval_record", "raw_results"),
        "Run the dataset-gated self evaluation for the new checkpoint and preserve the result for the next iteration's analysis stage.",
        routable=True,
    ),
)

STAGE_BY_ID = {stage.stage_id: stage for stage in STAGES}

TRAINING_FRAMEWORK_SKILLS: dict[str, tuple[str, ...]] = {
    "xtuner": ("oss-sft-runner",),
    "verl": ("oss-sft-runner",),
    "slime": ("oss-sft-runner",),
    "miles": ("oss-sft-runner",),
    "areal": ("oss-sft-runner",),
}
TRAINING_FRAMEWORKS = frozenset(TRAINING_FRAMEWORK_SKILLS)
DEFAULT_TRAINING_FRAMEWORK = "xtuner"

if TRAINING_FRAMEWORK_SKILLS[DEFAULT_TRAINING_FRAMEWORK] != STAGE_BY_ID["sft_runner"].skills:
    raise AssertionError(
        "training framework registry drifted from the sft_runner stage: "
        f"default={TRAINING_FRAMEWORK_SKILLS[DEFAULT_TRAINING_FRAMEWORK]}, "
        f"stage={STAGE_BY_ID['sft_runner'].skills}"
    )

ROUTABLE_STAGE_IDS: tuple[str, ...] = tuple(
    stage.stage_id for stage in STAGES if stage.routable
)

EVAL_STAGE_IDS: tuple[str, ...] = ("self_eval_runner",)

CROSS_ITERATION_EDGES: tuple[tuple[str, str, str], ...] = (
    ("self_eval_runner", "evaluation_results_analyzer", "baseline.eval_record"),
)


def ordered_stage_ids() -> list[str]:

    return [stage.stage_id for stage in STAGES]


def dependency_closure(selected: set[str]) -> set[str]:
    closure = set(selected)
    changed = True
    while changed:
        changed = False
        for stage_id in tuple(closure):
            for dependency in STAGE_BY_ID[stage_id].dependencies:
                if dependency not in closure:
                    closure.add(dependency)
                    changed = True
    return closure


def dependents_closure(selected: set[str]) -> set[str]:

    closure = set(selected)
    changed = True
    while changed:
        changed = False
        for stage in STAGES:
            if stage.stage_id in closure:
                continue
            if any(dependency in closure for dependency in stage.dependencies):
                closure.add(stage.stage_id)
                changed = True
    return closure

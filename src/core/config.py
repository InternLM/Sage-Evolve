"""Campaign configuration loading, path normalization, and static validation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.core.redaction import find_secret_config_keys, find_secret_config_values
from src.core.stages import (
    DEFAULT_TRAINING_FRAMEWORK,
    EVAL_STAGE_IDS,
    STAGE_BY_ID,
    TRAINING_FRAMEWORK_SKILLS,
    TRAINING_FRAMEWORKS,
    Stage,
    ordered_stage_ids,
)


SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SANDBOXES = {"read-only", "workspace-write", "danger-full-access"}
CLAUDE_PERMISSION_MODES = {"default", "plan", "acceptEdits", "bypassPermissions"}
LEGACY_STAGE_IDS = {"train_monitor"}

RETRYABLE_FAILURE_CLASSES = {
    "input",
    "evidence",
    "infrastructure",
    "scheduling",
    "data",
    "training",
    "evaluation",
    "agent",
    "unknown",
}
DEFAULT_STAGE_RETRY = {
    "max_attempts": 3,
    "on": ("infrastructure", "scheduling"),
    "backoff_seconds": 30,
}


class ConfigError(ValueError):

    pass


@dataclass(frozen=True)
class PipelineConfig:

    path: Path
    raw: dict[str, Any]
    campaign_id: str
    campaign_root: Path
    skills_root: Path
    iteration_id: str
    enabled_stages: tuple[str, ...]
    primary_eval_stage: str | None
    harness: str
    harness_configs: dict[str, dict[str, Any]]
    supervisor: dict[str, Any]

    @property
    def codex(self) -> dict[str, Any]:

        return self.harness_configs["codex"]

    @property
    def claude_code(self) -> dict[str, Any]:

        return self.harness_configs["claude_code"]

    @property
    def active_harness(self) -> dict[str, Any]:

        return self.harness_configs[self.harness]

    @property
    def harness_binary(self) -> str:

        return str(self.active_harness["binary"])

    @property
    def iteration_root(self) -> Path:

        return self.campaign_root / self.iteration_id

    @property
    def skills_snapshot_root(self) -> Path:

        return self.iteration_root / ".pipeline" / "skills_snapshot"

    @property
    def skill_snapshot_enabled(self) -> bool:

        pipeline = self.raw.get("pipeline", {})
        snapshot = pipeline.get("skill_snapshot", {})
        if not isinstance(snapshot, dict):
            return True
        return bool(snapshot.get("enabled", True))

    @property
    def effective_skills_root(self) -> Path:

        if self.skill_snapshot_enabled and self.skills_snapshot_root.is_dir():
            return self.skills_snapshot_root
        return self.skills_root

    @property
    def training_framework(self) -> str:

        inputs = self.raw.get("inputs", {})
        training = inputs.get("training", {}) if isinstance(inputs, dict) else {}
        if not isinstance(training, dict):
            return DEFAULT_TRAINING_FRAMEWORK
        return str(training.get("framework") or DEFAULT_TRAINING_FRAMEWORK)

    def stage_config(self, stage_id: str) -> dict[str, Any]:

        stages = self.raw.get("stages", {})
        value = stages.get(stage_id, {})
        result = dict(value) if isinstance(value, dict) else {}
        return result

    def harness_config_for_stage(
        self, harness: str, stage_id: str
    ) -> dict[str, Any]:

        block = self.harness_configs[harness]
        override = (block.get("stage_overrides") or {}).get(stage_id)
        if not override:
            return block
        merged = dict(block)
        merged.update(override)
        return merged

    def claude_code_for_stage(self, stage_id: str) -> dict[str, Any]:

        return self.harness_config_for_stage("claude_code", stage_id)

    def stage_runtime_env(self, stage_id: str) -> dict[str, str]:

        return {}

    def stage_skills(self, stage: Stage) -> tuple[str, ...]:

        if stage.stage_id == "sft_runner":
            return TRAINING_FRAMEWORK_SKILLS[self.training_framework]
        return stage.skills

    def stage_retry_policy(self, stage_id: str) -> dict[str, Any]:

        policy = {
            "max_attempts": DEFAULT_STAGE_RETRY["max_attempts"],
            "on": set(DEFAULT_STAGE_RETRY["on"]),
            "backoff_seconds": DEFAULT_STAGE_RETRY["backoff_seconds"],
        }
        override = self.stage_config(stage_id).get("retry")
        if isinstance(override, dict):
            if "max_attempts" in override:
                policy["max_attempts"] = override["max_attempts"]
            if "on" in override:
                policy["on"] = set(override["on"])
            if "backoff_seconds" in override:
                policy["backoff_seconds"] = override["backoff_seconds"]
        return policy


def _resolve(base: Path, value: str) -> Path:

    path = Path(os.path.expandvars(os.path.expanduser(value)))
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _require_safe_id(value: Any, label: str) -> str:

    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ConfigError(f"{label} must match {SAFE_ID.pattern}: {value!r}")
    return value


TRAINING_FRAMEWORK_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "xtuner": ((), ("framework_root", "config_template", "meta_template", "xtuner_path")),
    "verl": (("framework_root",), ()),
    "slime": (
        ("framework_root", "megatron_root", "model_args_file", "torch_dist_root"),
        (),
    ),
    "miles": (
        ("framework_root", "megatron_root", "model_args_file", "torch_dist_root"),
        (),
    ),
    "areal": (("framework_root",), ()),
}

_TRAINING_FIELD_PURPOSE: dict[str, str] = {
    "config_template": "the XTuner Python config template patched per iteration",
    "meta_template": "the XTuner dataset meta template",
    "xtuner_path": "legacy alias of framework_root for the XTuner checkout",
    "framework_root": "the framework checkout the training script imports",
    "megatron_root": "the Megatron-LM checkout the slime/miles trainer imports",
    "model_args_file": (
        "the frozen model-architecture definition "
        "(slime: a MODEL_ARGS=( shell file; miles: a .py exposing model_args())"
    ),
    "torch_dist_root": (
        "the campaign-level cache of HF→Megatron torch_dist conversions, "
        "written by the training job"
    ),
}

if set(TRAINING_FRAMEWORK_FIELDS) != set(TRAINING_FRAMEWORKS):
    raise AssertionError(
        "training framework field ownership drifted from the framework registry: "
        f"fields={sorted(TRAINING_FRAMEWORK_FIELDS)}, "
        f"registry={sorted(TRAINING_FRAMEWORKS)}"
    )

if set(_TRAINING_FIELD_PURPOSE) != {
    key
    for required, optional in TRAINING_FRAMEWORK_FIELDS.values()
    for key in (*required, *optional)
}:
    raise AssertionError(
        "every framework-owned training field needs a documented purpose: "
        f"documented={sorted(_TRAINING_FIELD_PURPOSE)}"
    )


def _validate_training_framework(training: dict[str, Any]) -> None:

    framework = training.get("framework")
    if framework is None:
        framework = DEFAULT_TRAINING_FRAMEWORK
    elif not isinstance(framework, str) or framework not in TRAINING_FRAMEWORKS:
        raise ConfigError(
            "inputs.training.framework must be one of "
            + ", ".join(sorted(TRAINING_FRAMEWORKS))
        )

    required, optional = TRAINING_FRAMEWORK_FIELDS[framework]
    owned = {*required, *optional}
    owners = {
        key: sorted(
            name
            for name, (other_required, other_optional) in TRAINING_FRAMEWORK_FIELDS.items()
            if key in (*other_required, *other_optional)
        )
        for key in _TRAINING_FIELD_PURPOSE
    }

    foreign = sorted(key for key in _TRAINING_FIELD_PURPOSE if key not in owned)
    present = [key for key in foreign if training.get(key) is not None]
    if present:
        detail = "; ".join(
            f"{key} belongs to {'/'.join(owners[key])}" for key in present
        )
        raise ConfigError(
            f"inputs.training.{{{', '.join(present)}}} are not read by the "
            f"{framework} framework ({detail}); remove them"
        )

    missing = [key for key in required if not training.get(key)]
    if missing:
        detail = "; ".join(f"{key} is {_TRAINING_FIELD_PURPOSE[key]}" for key in missing)
        raise ConfigError(
            f"the {framework} framework requires "
            f"inputs.training.{{{', '.join(missing)}}} ({detail})"
        )


def _validate_runtime_paths(raw: dict[str, Any]) -> None:

    inputs = raw.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ConfigError("inputs must be an object")

    def optional_object(parent: dict[str, Any], key: str, label: str) -> dict[str, Any]:
        value = parent.get(key)
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ConfigError(f"{label} must be an object")
        return value

    def optional_strings(parent: dict[str, Any], keys: tuple[str, ...], label: str) -> None:
        for key in keys:
            value = parent.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{label}.{key} must be a non-empty string")

    validator = optional_object(inputs, "validator", "inputs.validator")
    optional_strings(validator, ("custom_validator", "script", "python", "format", "root"), "inputs.validator")

    training = optional_object(inputs, "training", "inputs.training")
    optional_strings(
        training,
        (
            "config_template",
            "meta_template",
            "xtuner_path",
            "framework_root",
            "megatron_root",
            "model_args_file",
            "torch_dist_root",
            "venv_activate",
            "conda_sh",
            "conda_env",
            "master_addr",
        ),
        "inputs.training",
    )
    _validate_training_framework(training)

    rollout = optional_object(
        inputs, "rollout_deployment", "inputs.rollout_deployment"
    )
    optional_strings(
        rollout,
        ("model", "model_path", "deploy_run_dir"),
        "inputs.rollout_deployment",
    )


def _validate_positive_int(value: Any, label: str) -> int:

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{label} must be a positive integer")
    return value


def _validate_non_negative_int(value: Any, label: str) -> int:

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{label} must be a non-negative integer")
    return value


def _validate_stage_retry(value: Any, stage_id: str) -> None:

    label = f"stages.{stage_id}.retry"
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    unknown = sorted(set(value) - {"max_attempts", "on", "backoff_seconds"})
    if unknown:
        raise ConfigError(f"unknown {label} keys: {', '.join(unknown)}")
    if "max_attempts" in value:
        _validate_positive_int(value["max_attempts"], f"{label}.max_attempts")
    if "backoff_seconds" in value:
        _validate_non_negative_int(value["backoff_seconds"], f"{label}.backoff_seconds")
    if "on" in value:
        classes = value["on"]
        if not isinstance(classes, list) or not all(isinstance(item, str) for item in classes):
            raise ConfigError(f"{label}.on must be a list of failure_class strings")
        invalid = sorted(set(classes) - RETRYABLE_FAILURE_CLASSES)
        if invalid:
            raise ConfigError(
                f"{label}.on contains invalid failure classes: {', '.join(invalid)}; "
                f"allowed: {', '.join(sorted(RETRYABLE_FAILURE_CLASSES))}"
            )


def _normalize_codex(raw: dict[str, Any]) -> dict[str, Any]:

    codex = raw.get("codex", {})
    if not isinstance(codex, dict):
        raise ConfigError("codex must be an object")
    binary = codex.get("binary", "codex")
    sandbox = codex.get("sandbox", "workspace-write")
    timeout = codex.get("stage_timeout_seconds", 21600)
    capacity_retry_attempts = codex.get("capacity_retry_attempts", 3)
    capacity_retry_backoff_seconds = codex.get(
        "capacity_retry_backoff_seconds", 5
    )
    if not isinstance(binary, str) or not binary:
        raise ConfigError("codex.binary must be a non-empty string")
    if sandbox not in SANDBOXES:
        raise ConfigError(f"codex.sandbox must be one of {sorted(SANDBOXES)}")
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
        raise ConfigError("codex.stage_timeout_seconds must be a positive integer")
    if (
        isinstance(capacity_retry_attempts, bool)
        or not isinstance(capacity_retry_attempts, int)
        or capacity_retry_attempts < 1
    ):
        raise ConfigError("codex.capacity_retry_attempts must be a positive integer")
    if (
        isinstance(capacity_retry_backoff_seconds, bool)
        or not isinstance(capacity_retry_backoff_seconds, int)
        or capacity_retry_backoff_seconds < 0
    ):
        raise ConfigError(
            "codex.capacity_retry_backoff_seconds must be a non-negative integer"
        )
    extra_args = codex.get("extra_args", [])
    if not isinstance(extra_args, list) or not all(isinstance(item, str) for item in extra_args):
        raise ConfigError("codex.extra_args must be a list of strings")
    for optional_name in ("model", "profile"):
        optional_value = codex.get(optional_name)
        if optional_value is not None and not isinstance(optional_value, str):
            raise ConfigError(f"codex.{optional_name} must be a string or null")
    approve_for_me = codex.get("approve_for_me", True)
    if not isinstance(approve_for_me, bool):
        raise ConfigError("codex.approve_for_me must be a boolean")
    if approve_for_me and sandbox != "workspace-write":
        raise ConfigError(
            "codex.approve_for_me implies workspace-write and cannot be combined with another sandbox mode"
        )
    return {
        "binary": binary,
        "sandbox": sandbox,
        "approve_for_me": approve_for_me,
        "stage_timeout_seconds": timeout,
        "capacity_retry_attempts": capacity_retry_attempts,
        "capacity_retry_backoff_seconds": capacity_retry_backoff_seconds,
        "model": codex.get("model"),
        "profile": codex.get("profile"),
        "extra_args": extra_args,
    }


def _normalize_claude_code(raw: dict[str, Any]) -> dict[str, Any]:

    claude = raw.get("claude_code", {})
    if not isinstance(claude, dict):
        raise ConfigError("claude_code must be an object")
    known = {
        "binary",
        "model",
        "permission_mode",
        "add_dirs",
        "settings",
        "stage_timeout_seconds",
        "capacity_retry_attempts",
        "capacity_retry_backoff_seconds",
        "extra_args",
        "base_url",
        "auth_token_env",
        "small_fast_model",
        "env",
        "stage_overrides",
    }
    unknown = sorted(set(claude) - known)
    if unknown:
        raise ConfigError("unknown claude_code fields: " + ", ".join(unknown))

    binary = claude.get("binary", "claude")
    if not isinstance(binary, str) or not binary:
        raise ConfigError("claude_code.binary must be a non-empty string")

    permission_mode = claude.get("permission_mode", "acceptEdits")
    if permission_mode not in CLAUDE_PERMISSION_MODES:
        raise ConfigError(
            f"claude_code.permission_mode must be one of {sorted(CLAUDE_PERMISSION_MODES)}"
        )

    add_dirs = claude.get("add_dirs", [])
    if not isinstance(add_dirs, list) or not all(
        isinstance(item, str) and item.strip() for item in add_dirs
    ):
        raise ConfigError("claude_code.add_dirs must be a list of non-empty strings")

    settings = claude.get("settings")
    if settings is not None and (not isinstance(settings, str) or not settings.strip()):
        raise ConfigError("claude_code.settings must be a non-empty string or null")

    model = claude.get("model")
    if model is not None and not isinstance(model, str):
        raise ConfigError("claude_code.model must be a string or null")

    extra_args = claude.get("extra_args", [])
    if not isinstance(extra_args, list) or not all(
        isinstance(item, str) for item in extra_args
    ):
        raise ConfigError("claude_code.extra_args must be a list of strings")

    for optional_name in ("base_url", "auth_token_env", "small_fast_model"):
        optional_value = claude.get(optional_name)
        if optional_value is not None and (
            not isinstance(optional_value, str) or not optional_value.strip()
        ):
            raise ConfigError(f"claude_code.{optional_name} must be a non-empty string or null")
    base_url = claude.get("base_url")
    if base_url is not None and not model:
        raise ConfigError(
            "claude_code.model is required when claude_code.base_url is set "
            "(the self-hosted endpoint does not serve Claude model ids)"
        )

    extra_env = claude.get("env", {})
    if not _is_string_env(extra_env):
        raise ConfigError("claude_code.env must be an object of string values")

    stage_overrides = _normalize_claude_stage_overrides(claude.get("stage_overrides", {}))

    timeout = _validate_positive_int(
        claude.get("stage_timeout_seconds", 21600),
        "claude_code.stage_timeout_seconds",
    )
    capacity_retry_attempts = _validate_positive_int(
        claude.get("capacity_retry_attempts", 3),
        "claude_code.capacity_retry_attempts",
    )
    capacity_retry_backoff_seconds = _validate_non_negative_int(
        claude.get("capacity_retry_backoff_seconds", 5),
        "claude_code.capacity_retry_backoff_seconds",
    )

    return {
        "binary": binary,
        "model": model,
        "permission_mode": permission_mode,
        "add_dirs": list(add_dirs),
        "settings": settings,
        "stage_timeout_seconds": timeout,
        "capacity_retry_attempts": capacity_retry_attempts,
        "capacity_retry_backoff_seconds": capacity_retry_backoff_seconds,
        "extra_args": list(extra_args),
        "base_url": base_url,
        "auth_token_env": claude.get("auth_token_env"),
        "small_fast_model": claude.get("small_fast_model"),
        "env": dict(extra_env),
        "stage_overrides": stage_overrides,
    }


CLAUDE_STAGE_OVERRIDE_FIELDS = frozenset(
    {"base_url", "model", "small_fast_model", "auth_token_env", "env"}
)


def _is_string_env(value: Any) -> bool:
    return isinstance(value, dict) and all(
        isinstance(key, str) and key and isinstance(item, str) for key, item in value.items()
    )


def _normalize_claude_stage_overrides(value: Any) -> dict[str, dict[str, Any]]:

    if not isinstance(value, dict):
        raise ConfigError("claude_code.stage_overrides must be an object")
    allowed_stages = set(STAGE_BY_ID)
    normalized: dict[str, dict[str, Any]] = {}
    for stage_id, override in value.items():
        label = f"claude_code.stage_overrides.{stage_id}"
        if stage_id not in allowed_stages:
            raise ConfigError(
                f"{label}: unknown stage; allowed: {', '.join(sorted(allowed_stages))}"
            )
        if not isinstance(override, dict) or not override:
            raise ConfigError(f"{label} must be a non-empty object")
        unknown = sorted(set(override) - CLAUDE_STAGE_OVERRIDE_FIELDS)
        if unknown:
            raise ConfigError(f"{label} has unknown fields: {', '.join(unknown)}")
        for name in ("base_url", "model", "small_fast_model", "auth_token_env"):
            item = override.get(name)
            if item is not None and (not isinstance(item, str) or not item.strip()):
                raise ConfigError(f"{label}.{name} must be a non-empty string or null")
        if "env" in override and not _is_string_env(override["env"]):
            raise ConfigError(f"{label}.env must be an object of string values")
        if "base_url" in override and "model" not in override:
            raise ConfigError(f"{label} switches base_url and must also set model")
        if override.get("base_url") and not override.get("model"):
            raise ConfigError(f"{label}.model is required when base_url is set")
        normalized[stage_id] = dict(override)
    return normalized


def _normalize_common_harness_block(
    raw: dict[str, Any], name: str, known: set[str]
) -> dict[str, Any]:

    block = raw.get(name, {})
    if not isinstance(block, dict):
        raise ConfigError(f"{name} must be an object")
    unknown = sorted(set(block) - known)
    if unknown:
        raise ConfigError(f"unknown {name} fields: " + ", ".join(unknown))

    binary = block.get("binary", name)
    if not isinstance(binary, str) or not binary:
        raise ConfigError(f"{name}.binary must be a non-empty string")

    extra_args = block.get("extra_args", [])
    if not isinstance(extra_args, list) or not all(
        isinstance(item, str) for item in extra_args
    ):
        raise ConfigError(f"{name}.extra_args must be a list of strings")

    retry_markers = block.get("retry_markers", [])
    if not isinstance(retry_markers, list) or not all(
        isinstance(item, str) and item for item in retry_markers
    ):
        raise ConfigError(f"{name}.retry_markers must be a list of non-empty strings")

    env = block.get("env", {})
    if not _is_string_env(env):
        raise ConfigError(f"{name}.env must be an object of string values")

    return {
        "binary": binary,
        "stage_timeout_seconds": _validate_positive_int(
            block.get("stage_timeout_seconds", 21600),
            f"{name}.stage_timeout_seconds",
        ),
        "capacity_retry_attempts": _validate_positive_int(
            block.get("capacity_retry_attempts", 3),
            f"{name}.capacity_retry_attempts",
        ),
        "capacity_retry_backoff_seconds": _validate_non_negative_int(
            block.get("capacity_retry_backoff_seconds", 5),
            f"{name}.capacity_retry_backoff_seconds",
        ),
        "extra_args": list(extra_args),
        "retry_markers": list(retry_markers),
        "env": dict(env),
    }


def _optional_non_empty_string(block: dict[str, Any], label: str, name: str) -> str | None:

    value = block.get(name)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ConfigError(f"{label}.{name} must be a non-empty string or null")
    return value


def _normalize_opencode(raw: dict[str, Any]) -> dict[str, Any]:

    block = raw.get("opencode", {})
    if not isinstance(block, dict):
        raise ConfigError("opencode must be an object")
    normalized = _normalize_common_harness_block(
        raw,
        "opencode",
        {
            "binary",
            "model",
            "agent",
            "variant",
            "auto_approve",
            "stage_timeout_seconds",
            "capacity_retry_attempts",
            "capacity_retry_backoff_seconds",
            "extra_args",
            "retry_markers",
            "env",
        },
    )
    model = _optional_non_empty_string(block, "opencode", "model")
    if model is not None and "/" not in model:
        raise ConfigError(
            "opencode.model must be in provider/model form (e.g. anthropic/claude-opus-4-5)"
        )
    auto_approve = block.get("auto_approve", True)
    if not isinstance(auto_approve, bool):
        raise ConfigError("opencode.auto_approve must be a boolean")
    normalized.update(
        {
            "model": model,
            "agent": _optional_non_empty_string(block, "opencode", "agent"),
            "variant": _optional_non_empty_string(block, "opencode", "variant"),
            "auto_approve": auto_approve,
        }
    )
    return normalized


def _normalize_deepseek(raw: dict[str, Any]) -> dict[str, Any]:

    block = raw.get("deepseek", {})
    if not isinstance(block, dict):
        raise ConfigError("deepseek must be an object")
    if "model" in block:
        raise ConfigError(
            "deepseek.model is not supported: dsh headless takes its model from the "
            "profile's agentDefaultModel; set it in the profile or via deepseek.patches"
        )
    normalized = _normalize_common_harness_block(
        raw,
        "deepseek",
        {
            "binary",
            "profile",
            "patches",
            "stage_timeout_seconds",
            "capacity_retry_attempts",
            "capacity_retry_backoff_seconds",
            "extra_args",
            "retry_markers",
            "env",
        },
    )
    if normalized["binary"] == "deepseek":
        normalized["binary"] = "dsh"
    profile = block.get("profile", "headless")
    if not isinstance(profile, str) or not profile.strip():
        raise ConfigError("deepseek.profile must be a non-empty string")
    patches = block.get("patches", [])
    if not isinstance(patches, list) or not all(
        isinstance(item, str) and item.strip() for item in patches
    ):
        raise ConfigError("deepseek.patches must be a list of non-empty strings")
    normalized.update({"profile": profile, "patches": list(patches)})
    return normalized


HARNESS_NORMALIZERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "codex": _normalize_codex,
    "claude_code": _normalize_claude_code,
    "deepseek": _normalize_deepseek,
    "opencode": _normalize_opencode,
}
HARNESSES = frozenset(HARNESS_NORMALIZERS)


def normalize_harness_configs(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:

    return {name: normalizer(raw) for name, normalizer in HARNESS_NORMALIZERS.items()}


def _normalize_supervisor(raw: dict[str, Any]) -> dict[str, Any]:

    supervisor = raw.get("supervisor", {})
    if not isinstance(supervisor, dict):
        raise ConfigError("supervisor must be an object")
    known = {
        "enabled",
        "harness",
        "model",
        "max_attempts",
        "backoff_seconds",
        "allow_external_resubmit",
    }
    unknown = sorted(set(supervisor) - known)
    if unknown:
        raise ConfigError("unknown supervisor fields: " + ", ".join(unknown))

    enabled = supervisor.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError("supervisor.enabled must be a boolean")

    harness = supervisor.get("harness")
    if harness is not None and harness not in HARNESSES:
        raise ConfigError(f"supervisor.harness must be one of {sorted(HARNESSES)}")

    model = supervisor.get("model")
    if model is not None and not isinstance(model, str):
        raise ConfigError("supervisor.model must be a string or null")

    allow_external_resubmit = supervisor.get("allow_external_resubmit", False)
    if not isinstance(allow_external_resubmit, bool):
        raise ConfigError("supervisor.allow_external_resubmit must be a boolean")

    max_attempts = _validate_positive_int(
        supervisor.get("max_attempts", 5), "supervisor.max_attempts"
    )
    backoff_seconds = _validate_non_negative_int(
        supervisor.get("backoff_seconds", 30), "supervisor.backoff_seconds"
    )

    return {
        "enabled": enabled,
        "harness": harness,
        "model": model,
        "max_attempts": max_attempts,
        "backoff_seconds": backoff_seconds,
        "allow_external_resubmit": allow_external_resubmit,
    }


def normalize_supervisor(raw: dict[str, Any]) -> dict[str, Any]:

    return _normalize_supervisor(raw)


def _resolve_primary_eval_stage(
    pipeline: dict[str, Any], enabled_stages: tuple[str, ...]
) -> str | None:

    enabled_eval = tuple(s for s in enabled_stages if s in EVAL_STAGE_IDS)
    declared = pipeline.get("primary_eval_stage")
    if declared is not None:
        if not isinstance(declared, str) or declared not in EVAL_STAGE_IDS:
            raise ConfigError(
                "pipeline.primary_eval_stage must be one of " + ", ".join(EVAL_STAGE_IDS)
            )
        if declared not in enabled_eval:
            raise ConfigError(
                "pipeline.primary_eval_stage must be an enabled evaluation stage; "
                f"{declared!r} is not in enabled_stages"
            )
        return declared
    if len(enabled_eval) == 0:
        return None
    if len(enabled_eval) == 1:
        return enabled_eval[0]
    raise ConfigError(
        "pipeline.primary_eval_stage is required when both "
        + " and ".join(EVAL_STAGE_IDS)
        + " are enabled"
    )


def validate_pipeline_block(pipeline: dict[str, Any]) -> tuple[tuple[str, ...], str | None]:

    if not isinstance(pipeline, dict):
        raise ConfigError("pipeline must be an object")
    enabled = pipeline.get("enabled_stages", ordered_stage_ids())
    if not isinstance(enabled, list) or not all(isinstance(item, str) for item in enabled):
        raise ConfigError("pipeline.enabled_stages must be a list of stage IDs")
    unknown = sorted(set(enabled) - set(STAGE_BY_ID) - LEGACY_STAGE_IDS)
    if unknown:
        raise ConfigError(f"unknown enabled stages: {', '.join(unknown)}")
    if len(enabled) != len(set(enabled)):
        raise ConfigError("pipeline.enabled_stages contains duplicate stage IDs")
    enabled_set = set(enabled)
    enabled_stages = tuple(stage_id for stage_id in ordered_stage_ids() if stage_id in enabled_set)
    if not enabled_stages:
        raise ConfigError("at least one stage must be enabled")

    primary_eval_stage = _resolve_primary_eval_stage(pipeline, enabled_stages)
    return enabled_stages, primary_eval_stage


def load_config(path: str | Path) -> PipelineConfig:

    config_path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON config at {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be an object")
    if raw.get("schema_version") != "1.0":
        raise ConfigError("schema_version must be '1.0'")

    secret_keys = find_secret_config_keys(raw)
    if secret_keys:
        joined = ", ".join(secret_keys)
        raise ConfigError(
            f"credential-like config keys are forbidden ({joined}); use environment variables or skill secret files"
        )
    secret_values = find_secret_config_values(raw)
    if secret_values:
        joined = ", ".join(secret_values)
        raise ConfigError(
            f"credential-like config values are forbidden ({joined}); use environment variables or skill secret files"
        )

    campaign_id = _require_safe_id(raw.get("campaign_id"), "campaign_id")
    campaign_root_value = raw.get("campaign_root")
    skills_root_value = raw.get("skills_root")
    if not isinstance(campaign_root_value, str) or not campaign_root_value:
        raise ConfigError("campaign_root must be a non-empty path string")
    if not isinstance(skills_root_value, str) or not skills_root_value:
        raise ConfigError("skills_root must be a non-empty path string")
    campaign_root = _resolve(config_path.parent, campaign_root_value)
    skills_root = _resolve(config_path.parent, skills_root_value)

    iteration = raw.get("iteration")
    if not isinstance(iteration, dict):
        raise ConfigError("iteration must be an object")
    iteration_id = _require_safe_id(iteration.get("id"), "iteration.id")

    pipeline = raw.get("pipeline", {})
    enabled_stages, primary_eval_stage = validate_pipeline_block(pipeline)

    skill_snapshot = pipeline.get("skill_snapshot")
    if skill_snapshot is not None:
        if not isinstance(skill_snapshot, dict):
            raise ConfigError("pipeline.skill_snapshot must be an object")
        unknown_snapshot = sorted(set(skill_snapshot) - {"enabled"})
        if unknown_snapshot:
            raise ConfigError(
                "unknown pipeline.skill_snapshot fields: " + ", ".join(unknown_snapshot)
            )
        if not isinstance(skill_snapshot.get("enabled", True), bool):
            raise ConfigError("pipeline.skill_snapshot.enabled must be a boolean")

    _validate_runtime_paths(raw)

    stages_config = raw.get("stages", {})
    if not isinstance(stages_config, dict):
        raise ConfigError("stages must be an object")
    unknown_stage_config = sorted(
        set(stages_config) - set(STAGE_BY_ID) - LEGACY_STAGE_IDS
    )
    if unknown_stage_config:
        raise ConfigError(f"unknown stages config: {', '.join(unknown_stage_config)}")
    for stage_id, value in stages_config.items():
        if not isinstance(value, dict):
            raise ConfigError(f"stages.{stage_id} must be an object")
        instructions = value.get("instructions", "")
        if not isinstance(instructions, str):
            raise ConfigError(f"stages.{stage_id}.instructions must be a string")
        if "retry" in value:
            _validate_stage_retry(value["retry"], stage_id)

    normalized_supervisor = _normalize_supervisor(raw)

    harness = raw.get("harness", "codex")
    if harness not in HARNESSES:
        raise ConfigError(f"harness must be one of {sorted(HARNESSES)}")

    harness_configs = normalize_harness_configs(raw)

    return PipelineConfig(
        path=config_path,
        raw=raw,
        campaign_id=campaign_id,
        campaign_root=campaign_root,
        skills_root=skills_root,
        iteration_id=iteration_id,
        enabled_stages=enabled_stages,
        primary_eval_stage=primary_eval_stage,
        harness=harness,
        harness_configs=harness_configs,
        supervisor=normalized_supervisor,
    )

#!/usr/bin/env python3
"""Report static readiness for every enabled pipeline Stage."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.config import ConfigError, PipelineConfig, load_config  # noqa: E402
from src.core.stages import STAGES, TRAINING_FRAMEWORKS, Stage  # noqa: E402
from src.execution.engine import doctor  # noqa: E402


PLACEHOLDER = re.compile(
    r"((^|:)/absolute/path/|replace-with-|^Describe the |^需要|^TODO$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Check:
    """One non-secret preflight assertion displayed in a Stage report."""

    name: str
    ok: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        """Return the stable JSON representation used by CI and operators."""
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


def utc_now() -> str:
    """Return an audit-friendly UTC timestamp."""
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def value_at(root: dict[str, Any], dotted: str) -> Any:
    """Read a dotted object path, returning ``None`` when any segment is absent."""
    value: Any = root
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def configured(value: Any) -> bool:
    """Return whether a value is non-empty and not in a recognized example form."""
    if isinstance(value, str):
        return bool(value.strip()) and not PLACEHOLDER.search(value.strip())
    if isinstance(value, list):
        return bool(value)
    return value is not None


def check_value(raw: dict[str, Any], dotted: str) -> Check:
    """Check that a dotted config value exists and is not an example placeholder."""
    value = value_at(raw, dotted)
    return Check(dotted, configured(value), "configured" if configured(value) else "missing or placeholder")


def resolve_config_path(config: PipelineConfig, value: str) -> Path:
    """Resolve task paths using the same base directory rule as campaign config."""
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    if not path.is_absolute():
        path = config.path.parent / path
    return path.resolve()


def check_path(
    config: PipelineConfig,
    dotted: str,
    *,
    kind: str = "any",
    executable: bool = False,
) -> Check:
    """Check a configured local path without reading file contents."""
    value = value_at(config.raw, dotted)
    if not isinstance(value, str) or not configured(value):
        return Check(dotted, False, "missing or placeholder")
    path = resolve_config_path(config, value)
    exists = path.exists()
    if kind == "file":
        ok = path.is_file()
    elif kind == "dir":
        ok = path.is_dir()
    else:
        ok = exists
    if ok and executable:
        ok = os.access(path, os.X_OK)
    detail = str(path) if ok else f"not accessible as {kind}: {path}"
    return Check(dotted, ok, detail)


def check_validator(config: PipelineConfig) -> list[Check]:
    """Check the bundled minimal JSONL validator and any optional user overrides."""
    checks: list[Check] = []
    script_value = value_at(config.raw, "inputs.validator.script")
    if script_value is not None:
        checks.append(check_path(config, "inputs.validator.script", kind="file"))
    else:
        bundled = config.skills_root / "sft-data-validator" / "scripts" / "validate_sft_jsonl.py"
        checks.append(
            Check(
                "validator.bundled_script",
                bundled.is_file(),
                str(bundled) if bundled.is_file() else f"missing bundled validator: {bundled}",
            )
        )
    custom_value = value_at(config.raw, "inputs.validator.custom_validator")
    if custom_value is not None:
        checks.append(check_path(config, "inputs.validator.custom_validator", kind="file"))
    python_value = value_at(config.raw, "inputs.validator.python")
    if python_value is not None:
        checks.append(check_path(config, "inputs.validator.python", kind="file", executable=True))
    return checks


def planning_checks(config: PipelineConfig) -> list[Check]:
    """Check lineage and baseline evidence needed by the planning Agent."""
    checks = [check_value(config.raw, "iteration.experiment_id"), check_value(config.raw, "iteration.relation")]
    if value_at(config.raw, "iteration.relation") == "child":
        checks.extend(
            [
                check_value(config.raw, "iteration.parent_experiment_id"),
                check_value(config.raw, "iteration.hypothesis"),
                check_value(config.raw, "iteration.change_summary"),
                check_path(config, "baseline.checkpoint"),
                check_path(config, "baseline.eval_record", kind="file"),
            ]
        )
    return checks


def data_ingestion_checks(config: PipelineConfig) -> list[Check]:
    """Check that public-data discovery has a concrete target specification."""
    return [check_value(config.raw, "inputs.public_data_target")]


def validation_checks(config: PipelineConfig) -> list[Check]:
    """Check the source dataset and the validator toolchain."""
    return [
        check_path(config, "inputs.source_dataset", kind="file"),
        *check_validator(config),
    ]


def verl_checkout_check(config: PipelineConfig) -> Check:
    """Check that the configured framework checkout actually looks like verl.

    The skill pins the real entrypoint at run time (the current
    ``verl.trainer.sft_trainer`` and the legacy ``verl.trainer.fsdp_sft_trainer``
    live in the same package), so this only asserts that at least one known SFT
    trainer module is present — a wrong ``framework_root`` otherwise surfaces as
    a torchrun import error on 64 GPUs.
    """

    value = value_at(config.raw, "inputs.training.framework_root")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.framework_root_layout", False, "missing or placeholder")
    root = resolve_config_path(config, value)
    trainers = [
        name
        for name in ("sft_trainer.py", "fsdp_sft_trainer.py")
        if (root / "verl" / "trainer" / name).is_file()
    ]
    return Check(
        "inputs.training.framework_root_layout",
        bool(trainers),
        (
            "verl trainer modules: " + ", ".join(trainers)
            if trainers
            else f"no verl/trainer/{{sft_trainer,fsdp_sft_trainer}}.py under {root}"
        ),
    )


def slime_checkout_check(config: PipelineConfig) -> Check:
    """Check that the configured framework checkout actually looks like slime.

    slime's SFT surface is three files that must all be present: the Ray driver
    the job submits, the HF→Megatron converter the job runs first, and the SFT
    rollout function the launch spec points ``--rollout-function-path`` at. A
    wrong ``framework_root`` otherwise surfaces as a Ray job that fails after
    the whole gang-scheduled cluster is already up.
    """

    value = value_at(config.raw, "inputs.training.framework_root")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.framework_root_layout", False, "missing or placeholder")
    root = resolve_config_path(config, value)
    expected = (
        "train.py",
        "tools/convert_hf_to_torch_dist.py",
        "slime/rollout/sft_rollout.py",
    )
    missing = [name for name in expected if not (root / name).is_file()]
    return Check(
        "inputs.training.framework_root_layout",
        not missing,
        (
            f"slime SFT surface present under {root}"
            if not missing
            else f"missing under {root}: " + ", ".join(missing)
        ),
    )


def miles_checkout_check(config: PipelineConfig) -> Check:
    """Check that the configured framework checkout actually looks like miles.

    miles forked slime but renamed the package and moved the Ray driver: the SFT
    recipe submits ``train_async.py`` (``train.py`` imports sglang at module
    scope), and the SFT rollout lives at ``miles/rollout/sft_rollout.py``.
    """

    value = value_at(config.raw, "inputs.training.framework_root")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.framework_root_layout", False, "missing or placeholder")
    root = resolve_config_path(config, value)
    expected = (
        "train_async.py",
        "tools/convert_hf_to_torch_dist.py",
        "miles/rollout/sft_rollout.py",
    )
    missing = [name for name in expected if not (root / name).is_file()]
    return Check(
        "inputs.training.framework_root_layout",
        not missing,
        (
            f"miles SFT surface present under {root}"
            if not missing
            else f"missing under {root}: " + ", ".join(missing)
        ),
    )


def miles_model_args_file_check(config: PipelineConfig) -> Check:
    """Check that the frozen model file is a miles ``scripts/models/*.py`` module.

    The run script imports it and calls ``model_args()``; a slime-style
    ``MODEL_ARGS=(`` shell file would only fail once the job starts.
    """

    value = value_at(config.raw, "inputs.training.model_args_file")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.model_args_file_shape", False, "missing or placeholder")
    path = resolve_config_path(config, value)
    if not path.is_file():
        return Check("inputs.training.model_args_file_shape", False, f"not a file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return Check("inputs.training.model_args_file_shape", False, f"unreadable: {exc}")
    declares = path.suffix == ".py" and re.search(r"^def model_args\(", text, re.MULTILINE) is not None
    return Check(
        "inputs.training.model_args_file_shape",
        declares,
        (
            f"defines model_args() in {path.name}"
            if declares
            else f"{path} must be a .py file defining model_args() (miles scripts/models/*.py)"
        ),
    )


def areal_checkout_check(config: PipelineConfig) -> Check:
    """Check that the configured framework checkout actually looks like AReaL.

    AReaL's SFT surface in SPMD mode is the ``SFTTrainer`` class, the
    ``SFTConfig`` / ``load_expr_config`` definitions, and ``Saver`` for native
    HF checkpoints. Verifying all three here catches a wrong ``framework_root``
    before an agent or 64-GPU job is started.
    """

    value = value_at(config.raw, "inputs.training.framework_root")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.framework_root_layout", False, "missing or placeholder")
    root = resolve_config_path(config, value)
    expected = (
        "areal/trainer/sft_trainer.py",
        "areal/api/cli_args.py",
        "areal/utils/saver.py",
    )
    missing = [name for name in expected if not (root / name).is_file()]
    return Check(
        "inputs.training.framework_root_layout",
        not missing,
        (
            f"AReaL SFT surface present under {root}"
            if not missing
            else f"missing under {root}: " + ", ".join(missing)
        ),
    )


def megatron_checkout_check(config: PipelineConfig) -> Check:
    """Check that ``inputs.training.megatron_root`` is a Megatron-LM checkout.

    slime does not vendor Megatron; it imports it from ``PYTHONPATH``, and most
    of the launch spec's flags are parsed by Megatron's own argparse rather than
    slime's. A missing or wrong checkout makes every one of those flags an
    unrecognized argument.
    """

    value = value_at(config.raw, "inputs.training.megatron_root")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.megatron_root_layout", False, "missing or placeholder")
    root = resolve_config_path(config, value)
    marker = root / "megatron" / "training" / "arguments.py"
    return Check(
        "inputs.training.megatron_root_layout",
        marker.is_file(),
        f"megatron/training/arguments.py {'present' if marker.is_file() else 'missing'} under {root}",
    )


def model_args_file_check(config: PipelineConfig) -> Check:
    """Check that the frozen ``MODEL_ARGS`` file declares the array it is named for.

    The run script sources this file and asserts ``MODEL_ARGS`` is a non-empty
    bash array; catching an empty or misnamed file here keeps that from being a
    job-time failure. The architecture values themselves are the skill's to
    cross-check against the base model's ``config.json``.
    """

    value = value_at(config.raw, "inputs.training.model_args_file")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.model_args_file_shape", False, "missing or placeholder")
    path = resolve_config_path(config, value)
    if not path.is_file():
        return Check("inputs.training.model_args_file_shape", False, f"not a file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return Check("inputs.training.model_args_file_shape", False, f"unreadable: {exc}")
    declares = re.search(r"^\s*MODEL_ARGS=\(", text, re.MULTILINE) is not None
    return Check(
        "inputs.training.model_args_file_shape",
        declares,
        (
            f"declares MODEL_ARGS=( in {path.name}"
            if declares
            else f"no MODEL_ARGS=( declaration in {path}"
        ),
    )


def torch_dist_root_check(config: PipelineConfig) -> Check:
    """Check that the torch_dist conversion cache is writable from this host.

    Unlike every other training path this one is written, not read: the job
    converts the base model into it on first use and later iterations reuse the
    result. A read-only or missing cache root fails the job after it has already
    claimed its GPUs.
    """

    value = value_at(config.raw, "inputs.training.torch_dist_root")
    if not isinstance(value, str) or not configured(value):
        return Check("inputs.training.torch_dist_root_writable", False, "missing or placeholder")
    root = resolve_config_path(config, value)
    if not root.is_dir():
        return Check(
            "inputs.training.torch_dist_root_writable",
            False,
            f"not a directory: {root} (create it; the job writes conversions here)",
        )
    writable = os.access(root, os.W_OK | os.X_OK)
    return Check(
        "inputs.training.torch_dist_root_writable",
        writable,
        f"{root} {'writable' if writable else 'not writable from this host'}",
    )


def xtuner_checkout_check(config: PipelineConfig) -> Check:
    """Check that the configured XTuner checkout looks like an XTuner repository.

    Accepts ``inputs.training.framework_root`` (preferred, consistent with all
    other backends) or legacy ``inputs.training.xtuner_path``.
    """

    value = value_at(config.raw, "inputs.training.framework_root") or value_at(
        config.raw, "inputs.training.xtuner_path"
    )
    if not isinstance(value, str) or not configured(value):
        return Check(
            "inputs.training.framework_root_layout",
            False,
            "missing or placeholder (set inputs.training.framework_root or xtuner_path)",
        )
    root = resolve_config_path(config, value)
    if not root.is_dir():
        return Check("inputs.training.framework_root_layout", False, f"not a directory: {root}")
    has_pkg = (root / "xtuner").is_dir()
    return Check(
        "inputs.training.framework_root_layout",
        has_pkg,
        f"xtuner package present under {root}" if has_pkg else f"missing xtuner/ package under {root}",
    )


def xtuner_config_template_check(config: PipelineConfig) -> Check:
    """Check ``inputs.training.config_template`` when configured for XTuner."""

    value = value_at(config.raw, "inputs.training.config_template")
    if value is None:
        return Check("inputs.training.config_template", True, "not configured (optional)")
    return check_path(config, "inputs.training.config_template", kind="file")


def xtuner_meta_template_check(config: PipelineConfig) -> Check:
    """Check ``inputs.training.meta_template`` when configured for XTuner."""

    value = value_at(config.raw, "inputs.training.meta_template")
    if value is None:
        return Check("inputs.training.meta_template", True, "not configured (optional)")
    return check_path(config, "inputs.training.meta_template", kind="file")


# Per-framework required paths and layout checks, aligned 1:1 with stages.TRAINING_FRAMEWORK_SKILLS.
TRAINING_FRAMEWORK_CHECKS: dict[
    str,
    tuple[tuple[tuple[str, str], ...], tuple[Callable[[PipelineConfig], Check], ...]],
] = {
    "xtuner": (
        (),
        (
            xtuner_checkout_check,
            xtuner_config_template_check,
            xtuner_meta_template_check,
        ),
    ),
    "verl": (
        (("inputs.training.framework_root", "dir"),),
        (verl_checkout_check,),
    ),
    "slime": (
        (
            ("inputs.training.framework_root", "dir"),
            ("inputs.training.megatron_root", "dir"),
            ("inputs.training.model_args_file", "file"),
            ("inputs.training.torch_dist_root", "dir"),
        ),
        (
            slime_checkout_check,
            megatron_checkout_check,
            model_args_file_check,
            torch_dist_root_check,
        ),
    ),
    "miles": (
        (
            ("inputs.training.framework_root", "dir"),
            ("inputs.training.megatron_root", "dir"),
            ("inputs.training.model_args_file", "file"),
            ("inputs.training.torch_dist_root", "dir"),
        ),
        (
            miles_checkout_check,
            megatron_checkout_check,
            miles_model_args_file_check,
            torch_dist_root_check,
        ),
    ),
    "areal": (
        (("inputs.training.framework_root", "dir"),),
        (areal_checkout_check,),
    ),
}


def training_checks(config: PipelineConfig) -> list[Check]:
    """Check model inputs, the selected framework's paths, and the declared GPU budget."""
    framework = config.training_framework
    framework_paths, extra_checks = TRAINING_FRAMEWORK_CHECKS[framework]
    checks = [
        Check("inputs.training.framework", True, framework),
        check_path(config, "inputs.base_model", kind="dir"),
        check_path(config, "inputs.parent_checkpoint", kind="dir"),
        *(check_path(config, dotted, kind=kind) for dotted, kind in framework_paths),
        *(build(config) for build in extra_checks),
    ]

    def _is_pos_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 1

    preferred = value_at(config.raw, "inputs.training_budget.preferred_gpus")
    minimum = value_at(config.raw, "inputs.training_budget.minimum_gpus")
    epochs = value_at(config.raw, "inputs.training_budget.epochs")
    preferred_ok = _is_pos_int(preferred)
    minimum_ok = _is_pos_int(minimum) and (not preferred_ok or minimum <= preferred)
    checks.extend(
        [
            Check(
                "inputs.training_budget.preferred_gpus",
                preferred_ok,
                str(preferred) if preferred_ok else f"{preferred}; must be a positive integer",
            ),
            Check(
                "inputs.training_budget.minimum_gpus",
                minimum_ok,
                (
                    str(minimum)
                    if minimum_ok
                    else f"{minimum}; must be a positive integer <= preferred_gpus ({preferred})"
                ),
            ),
            Check(
                "inputs.training_budget.epochs",
                isinstance(epochs, (int, float)) and not isinstance(epochs, bool) and epochs > 0,
                str(epochs),
            ),
        ]
    )
    for field in ("gpus_per_node", "num_nodes"):
        val = value_at(config.raw, f"inputs.training.{field}")
        if val is not None:
            ok = _is_pos_int(val)
            checks.append(
                Check(
                    f"inputs.training.{field}",
                    ok,
                    str(val) if ok else f"{val}; must be a positive integer",
                )
            )
    return checks


def self_evaluation_checks(config: PipelineConfig) -> list[Check]:
    """Check the self-eval runner's rollout/judge config and dataset allowlist presence.

    Self-eval is skill-owned: the ``oss-eval-runner`` skill ships its shared,
    rollout, and per-dataset configs under ``skills/oss-eval-runner/configs``.
    This static check only confirms those files are present; the skill validates
    endpoints, ``enabled_datasets`` matching, and credentials at run time.
    """
    configs_root = config.skills_root / "oss-eval-runner" / "configs"
    shared = configs_root / "shared.json"
    rollout = configs_root / "rollout.json"
    datasets_dir = configs_root / "datasets"
    return [
        Check("self_eval.shared_config", shared.is_file(), str(shared) if shared.is_file() else "missing shared.json"),
        Check("self_eval.rollout_config", rollout.is_file(), str(rollout) if rollout.is_file() else "missing rollout.json"),
        Check(
            "self_eval.datasets",
            datasets_dir.is_dir() and any(datasets_dir.glob("*.json")),
            str(datasets_dir) if datasets_dir.is_dir() else "missing datasets directory",
        ),
    ]


def analysis_checks(config: PipelineConfig) -> list[Check]:
    """Check direct-parent evaluation evidence used for comparison."""
    return [check_path(config, "baseline.eval_record", kind="file")]


STAGE_CHECKS: dict[str, Callable[[PipelineConfig], list[Check]]] = {
    "evaluation_results_analyzer": analysis_checks,
    "experiment_memory_update": lambda unused: [],
    "experiment_plan": planning_checks,
    "new_data_public_ingestion": data_ingestion_checks,
    "sft_data_validator": validation_checks,
    "sft_runner": training_checks,
    "self_eval_runner": self_evaluation_checks,
}

# 漏改一侧会让某个合法 framework 在 preflight 直接 KeyError，或让一个无人检查的
# framework 悄悄通过；两者都应在 import 期暴露。
if set(TRAINING_FRAMEWORK_CHECKS) != set(TRAINING_FRAMEWORKS):
    raise AssertionError(
        "training framework preflight checks drifted from stages.TRAINING_FRAMEWORKS: "
        f"preflight-only={sorted(set(TRAINING_FRAMEWORK_CHECKS) - TRAINING_FRAMEWORKS)}, "
        f"stages-only={sorted(TRAINING_FRAMEWORKS - set(TRAINING_FRAMEWORK_CHECKS))}"
    )


def stage_report(config: PipelineConfig, stage: Stage) -> dict[str, Any]:
    """Build one Stage's static readiness result without external mutations."""
    enabled = stage.stage_id in config.enabled_stages
    skills = list(config.stage_skills(stage))
    if not enabled:
        return {
            "stage_id": stage.stage_id,
            "phase": stage.phase,
            "status": "disabled",
            "dependencies": list(stage.dependencies),
            "skills": skills,
            "checks": [],
        }
    checks = STAGE_CHECKS[stage.stage_id](config)
    return {
        "stage_id": stage.stage_id,
        "phase": stage.phase,
        "status": "ready" if all(check.ok for check in checks) else "blocked",
        "dependencies": list(stage.dependencies),
        "skills": skills,
        "checks": [check.as_dict() for check in checks],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the stage preflight command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load a campaign and emit static readiness for every canonical Stage."""
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    stages = [stage_report(config, stage) for stage in STAGES]
    blocked = [item["stage_id"] for item in stages if item["status"] == "blocked"]
    report = {
        "schema_version": "1.0",
        "created_at": utc_now(),
        "config": str(config.path),
        "ok": not blocked and doctor(config)["ok"],
        "blocked_stages": blocked,
        "doctor": doctor(config),
        "stages": stages,
        "notes": [
            "This report performs local static checks only; it does not launch deployments, training, or evaluations.",
            "Runtime-only stages become meaningful after their upstream submission artifacts exist.",
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

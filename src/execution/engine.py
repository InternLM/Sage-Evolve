"""Resumable stage execution engine, output contract checks, and recovery."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from src.core.config import PipelineConfig
from src.core.stages import (
    CROSS_ITERATION_EDGES,
    ROUTABLE_STAGE_IDS,
    STAGE_BY_ID,
    STAGES,
    Stage,
    dependency_closure,
)
from src.core.state import RunLock, StateStore, atomic_write_json, utc_now
from src.execution.supervisor import Supervisor, SupervisorDecision
from src.harness.base import StageExecutor, build_executor
from src.harness.codex import AgentResult, AbortRequested
from src.interaction import expert_interrupt
from src.monitoring.train_monitor import LightweightTrainMonitor


TERMINAL_SUCCESS = {"succeeded", "skipped"}
STOP_STATUSES = {"waiting", "blocked", "failed"}
PLAN_SKIP_SUMMARY = "not selected by plan this iteration"
HALTED_BY_EXPERT = "halted_by_expert"
_ABORT_WATCH_POLL_SECONDS = 2.0
EXTERNAL_JOB_STAGES = {"sft_runner", "self_eval_runner"}
FAILURE_CLASSES = {
    "none",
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


def self_training_configured(config: PipelineConfig) -> bool:
    inputs = config.raw.get("inputs", {})
    return isinstance(inputs, dict) and isinstance(inputs.get("training"), dict)


class StageContractError(RuntimeError):

    pass


def _derive_frozen_train_config(submission: dict[str, Any]) -> dict[str, Any]:

    def _artifact(path_key: str) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        if submission.get(path_key):
            entry["path"] = submission[path_key]
        return entry

    manifest: dict[str, Any] = {
        "artifact_type": "frozen_train_config_manifest",
        "schema_version": "1.0",
        "iteration": submission.get("iteration"),
        "campaign_id": submission.get("campaign_id"),
        "stage": "sft_runner",
        "framework": submission.get("framework"),
        "launcher": submission.get("launcher", "local_bash"),
        "frozen": True,
        "reconstruction_note": (
            "Engine-derived from the frozen train_submission.json because the "
            "sft_runner agent returned waiting without emitting frozen_train_config. "
            "Every field is a verbatim copy of the already-frozen submission record; "
            "no train config, meta, or script was read or edited."
        ),
        "job_id": submission.get("job_id"),
        "job_name": submission.get("job_name"),
        "pid": submission.get("pid"),
        "exit_code_path": submission.get("exit_code_path"),
        "train_log_path": submission.get("train_log_path") or submission.get("log_path"),
        "config": _artifact("config_path"),
        "meta": _artifact("meta_path"),
        "launch_script": _artifact("launch_script") or _artifact("submit_script"),
        "submit_script": _artifact("submit_script") or _artifact("launch_script"),
        "train_script": _artifact("train_script"),
        "base_model_path": submission.get("base_model_path"),
        "work_dir": submission.get("work_dir"),
        "resource_plan": submission.get("resource_plan", {}),
        "frozen_scientific_settings": submission.get("frozen_scientific_settings", {}),
    }
    return manifest


def _ensure_sft_frozen_config(
    config: PipelineConfig, output: dict[str, Any]
) -> str | None:

    declared = {item["name"] for item in output["outputs"]}
    if "frozen_train_config" in declared:
        return None

    results_dir = config.iteration_root / "results"
    frozen_path = results_dir / "frozen_train_config.json"
    if frozen_path.is_file():
        return str(frozen_path)

    if "train_submission" not in declared:
        return None

    submission_path = results_dir / "train_submission.json"
    if not submission_path.is_file():
        raise StageContractError(
            "sft_runner declared train_submission but results/train_submission.json is "
            "missing; cannot derive frozen_train_config"
        )
    try:
        submission = json.loads(submission_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageContractError(
            f"sft_runner train_submission.json is unreadable: {exc}"
        ) from exc

    manifest = _derive_frozen_train_config(submission)
    atomic_write_json(frozen_path, manifest)
    try:
        os.chmod(frozen_path, 0o444)
    except OSError:
        pass
    return str(frozen_path)


def _scope_roots(config: PipelineConfig, scopes: tuple[str, ...]) -> list[Path]:

    roots = {
        "iteration": config.iteration_root,
        "campaign_logs": config.campaign_root / "logs",
        "campaign_memory": config.campaign_root / "memory",
    }
    try:
        return [roots[scope].resolve() for scope in scopes]
    except KeyError as exc:
        raise StageContractError(f"unknown artifact scope: {exc.args[0]}") from exc


def _owned_path(
    config: PipelineConfig,
    value: str,
    scopes: tuple[str, ...],
    *,
    require_exists: bool = True,
) -> Path | None:

    scope_roots = _scope_roots(config, scopes)

    def _in_scope(resolved: Path) -> bool:
        return any(
            resolved == root or resolved.is_relative_to(root) for root in scope_roots
        )

    path = Path(value).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        anchors = [config.campaign_root, *config.campaign_root.parents]
        candidates = [anchor / path for anchor in anchors]

    resolved_candidates = [candidate.resolve() for candidate in candidates]

    in_scope = [resolved for resolved in resolved_candidates if _in_scope(resolved)]
    if not in_scope:
        raise StageContractError(
            f"artifact is outside allowed campaign scopes {scopes}: {value}"
        )
    existing = next((resolved for resolved in in_scope if resolved.exists()), None)
    resolved = existing if existing is not None else in_scope[0]
    if not resolved.exists():
        if require_exists:
            raise StageContractError(f"artifact does not exist: {resolved}")
        return None
    return resolved


def validate_agent_output(
    config: PipelineConfig, stage: Stage, result: AgentResult
) -> tuple[dict[str, Any], dict[str, str], list[str]]:

    if result.error:
        raise StageContractError(result.error)
    if result.return_code != 0:
        raise StageContractError(
            f"{config.harness} agent exited with status {result.return_code}"
        )
    output = result.output
    if not isinstance(output, dict):
        raise StageContractError("missing structured agent output")
    required_fields = {
        "status",
        "summary",
        "outputs",
        "artifacts",
        "metrics",
        "next_actions",
        "failure_class",
    }
    if set(output) != required_fields:
        raise StageContractError(
            f"output fields differ from contract: expected {sorted(required_fields)}, got {sorted(output)}"
        )
    status = output["status"]
    if not isinstance(status, str) or status not in {
        "succeeded",
        "waiting",
        "blocked",
        "failed",
        "skipped",
    }:
        raise StageContractError(f"invalid agent status: {status!r}")
    if status == "skipped" and not stage.allow_agent_skip:
        raise StageContractError(f"stage {stage.stage_id} cannot skip itself when enabled")
    if not isinstance(output["summary"], str) or not output["summary"].strip():
        raise StageContractError("summary must be a non-empty string")
    if not isinstance(output["failure_class"], str) or output["failure_class"] not in FAILURE_CLASSES:
        raise StageContractError(f"invalid failure_class: {output['failure_class']!r}")
    if not isinstance(output["outputs"], list) or not isinstance(output["artifacts"], list):
        raise StageContractError("outputs and artifacts must be arrays")

    output_paths: dict[str, str] = {}
    waiting_output_artifacts: list[str] = []
    for item in output["outputs"]:
        if not isinstance(item, dict) or set(item) != {"name", "path"}:
            raise StageContractError("each output must contain only name and path")
        name, path = item["name"], item["path"]
        if not isinstance(name, str) or not isinstance(path, str) or not name or not path:
            raise StageContractError("output name and path must be non-empty strings")
        if name in output_paths:
            raise StageContractError(f"duplicate output name: {name}")
        if status in {"succeeded", "skipped"}:
            output_paths[name] = str(_owned_path(config, path, stage.allowed_output_scopes))
        elif status == "waiting":
            if name not in stage.required_outputs:
                raise StageContractError(
                    f"unexpected outputs for {stage.stage_id}: {name}; record supporting evidence under artifacts"
                )
            waiting_output_artifacts.append(
                str(_owned_path(config, path, stage.allowed_output_scopes))
            )
        else:
            output_paths[name] = path

    if stage.stage_id == "sft_runner":
        if status == "succeeded" and self_training_configured(config):
            train_status_path = Path(output_paths.get("train_status", ""))
            checkpoint_record_path = Path(output_paths.get("final_checkpoint", ""))
            try:
                train_status = json.loads(train_status_path.read_text(encoding="utf-8"))
                checkpoint_record = json.loads(
                    checkpoint_record_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as exc:
                raise StageContractError(
                    "sft_runner cannot claim completion without readable monitor records"
                ) from exc
            checkpoint = Path(str(checkpoint_record.get("checkpoint", "")))
            if (
                train_status.get("status") != "completed"
                or checkpoint_record.get("validation_status") != "passed"
                or not checkpoint.is_dir()
            ):
                raise StageContractError(
                    "sft_runner completion requires completed train_status and a validated checkpoint"
                )
        allowed_handoff = {"train_submission", "frozen_train_config"}
        if status == "waiting" and not {item["name"] for item in output["outputs"]}.issubset(allowed_handoff):
            raise StageContractError(
                "sft_runner waiting output may contain only train_submission and frozen_train_config"
            )
        if status == "waiting":
            healed = _ensure_sft_frozen_config(config, output)
            if healed is not None and healed not in waiting_output_artifacts:
                waiting_output_artifacts.append(healed)

    publishes_required_outputs = status in {"succeeded", "skipped"}
    if publishes_required_outputs:
        missing = set(stage.required_outputs) - set(output_paths)
        if missing:
            raise StageContractError(f"missing required outputs: {', '.join(sorted(missing))}")
        unexpected = set(output_paths) - set(stage.required_outputs)
        if unexpected:
            raise StageContractError(
                f"unexpected outputs for {stage.stage_id}: {', '.join(sorted(unexpected))}; record supporting evidence under artifacts"
            )
        if output["failure_class"] != "none":
            raise StageContractError(f"{status} output must use failure_class=none")
    elif output_paths:
        raise StageContractError(f"{status} output must keep outputs empty; use artifacts for partial evidence")

    if not isinstance(output["metrics"], list) or not isinstance(output["next_actions"], list):
        raise StageContractError("metrics and next_actions must be arrays")
    for item in output["metrics"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "value"}
            or not all(isinstance(item[key], str) for key in ("name", "value"))
        ):
            raise StageContractError("each metric must contain string name and value fields")
    if not all(isinstance(item, str) for item in output["next_actions"]):
        raise StageContractError("next_actions entries must be strings")
    if status in {"succeeded", "waiting", "skipped"} and output["failure_class"] != "none":
        raise StageContractError(f"{status} output must use failure_class=none")
    if status in {"blocked", "failed"} and output["failure_class"] == "none":
        raise StageContractError(f"{status} output requires a failure_class")

    artifacts: list[str] = []
    for value in output["artifacts"]:
        if not isinstance(value, str) or not value:
            raise StageContractError("artifact paths must be non-empty strings")
        try:
            resolved_artifact = _owned_path(
                config,
                value,
                ("iteration", "campaign_logs", "campaign_memory"),
                require_exists=False,
            )
        except StageContractError:
            resolved_artifact = None
        if resolved_artifact is not None:
            artifacts.append(str(resolved_artifact))
    for value in waiting_output_artifacts:
        if value not in artifacts:
            artifacts.append(value)
    return output, output_paths, artifacts


_SNAPSHOT_IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "secrets",
    "*.pyc",
    "*.env",
    "*.pem",
    "*.key",
)


def ensure_skills_snapshot(config: PipelineConfig) -> Path | None:

    if not config.skill_snapshot_enabled:
        return None
    if not config.skills_root.is_dir():
        raise RuntimeError(f"skills root does not exist: {config.skills_root}")
    snapshot = config.skills_snapshot_root
    if snapshot.is_dir():
        return snapshot
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    staging = snapshot.parent / f"{snapshot.name}.tmp.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(
        config.skills_root, staging, symlinks=True, ignore=_SNAPSHOT_IGNORE
    )
    try:
        os.replace(staging, snapshot)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        if snapshot.is_dir():
            return snapshot
        raise
    return snapshot


def provision_skills(config: PipelineConfig) -> list[Path]:

    skills_root = config.effective_skills_root
    if not skills_root.is_dir():
        raise RuntimeError(f"skills root does not exist: {skills_root}")
    destination = config.campaign_root / ".agents" / "skills"
    destination.mkdir(parents=True, exist_ok=True)
    required_skills = {"iteration-logger"}
    for stage_id in config.enabled_stages:
        required_skills.update(config.stage_skills(STAGE_BY_ID[stage_id]))
    installed: list[Path] = []
    for name in sorted(required_skills):
        source = skills_root / name
        if not (source / "SKILL.md").is_file():
            raise RuntimeError(f"required skill is missing SKILL.md: {source}")
        target = destination / name
        if target.is_symlink():
            if target.resolve() != source.resolve():
                replacement = destination / f".{name}.next"
                if replacement.exists() or replacement.is_symlink():
                    replacement.unlink()
                replacement.symlink_to(source, target_is_directory=True)
                os.replace(replacement, target)
        elif target.exists():
            raise RuntimeError(
                f"refusing to replace existing non-symlink skill directory: {target}"
            )
        else:
            target.symlink_to(source, target_is_directory=True)
        installed.append(target)
    return installed


def build_context(
    config: PipelineConfig,
    state: dict[str, Any],
    stage: Stage,
    attempt: int,
) -> dict[str, Any]:

    upstream = {}
    for candidate in STAGES:
        if candidate.stage_id == stage.stage_id:
            break
        entry = state["stages"][candidate.stage_id]
        if entry["status"] not in TERMINAL_SUCCESS:
            continue
        upstream[candidate.stage_id] = {
            "status": entry["status"],
            "summary": entry.get("summary", ""),
            "outputs": entry.get("outputs", {}),
            "artifacts": entry.get("artifacts", []),
        }
    return {
        "schema_version": "1.0",
        "campaign_id": config.campaign_id,
        "campaign_root": str(config.campaign_root),
        "iteration_id": config.iteration_id,
        "iteration_root": str(config.iteration_root),
        "stage": {
            "id": stage.stage_id,
            "phase": stage.phase,
            "purpose": stage.purpose,
            "required_outputs": list(stage.required_outputs),
            "attempt": attempt,
            "direct_dependencies": list(stage.dependencies),
            "cross_iteration_inputs": [
                {
                    "source_stage": source,
                    "config_field": config_field,
                }
                for source, destination, config_field in CROSS_ITERATION_EDGES
                if destination == stage.stage_id
            ],
        },
        "baseline": config.raw.get("baseline", {}),
        "iteration": config.raw["iteration"],
        "inputs": config.raw.get("inputs", {}),
        "stage_config": config.stage_config(stage.stage_id),
        "upstream": upstream,
        "pending_expert_guidance": expert_interrupt.read_pending_guidance(
            config, stage.stage_id
        ),
        "pipeline_state": str(config.iteration_root / ".pipeline" / "state.json"),
        "canonical_skills_root": str(config.effective_skills_root),
    }


class PipelineEngine:

    def __init__(
        self,
        config: PipelineConfig,
        executor_factory: Callable[[PipelineConfig], StageExecutor] = build_executor,
        monitor_factory: Callable[[PipelineConfig], LightweightTrainMonitor] = LightweightTrainMonitor,
        supervisor_factory: Callable[[PipelineConfig], Any] | None = None,
    ):

        self.config = config
        self.store = StateStore(config)
        self.executor = executor_factory(config)
        self.train_monitor = monitor_factory(config)
        if supervisor_factory is not None:
            self.supervisor = supervisor_factory(config)
        elif config.supervisor.get("enabled"):
            self.supervisor = Supervisor(config)
        else:
            self.supervisor = None
        self._expert_interrupt_pending = False

    def _selected_stages(
        self, stage_id: str | None = None, until_stage: str | None = None
    ) -> list[Stage]:

        enabled = set(self.config.enabled_stages)
        if stage_id:
            if stage_id not in STAGE_BY_ID:
                raise RuntimeError(f"unknown stage: {stage_id}")
            if stage_id not in enabled:
                raise RuntimeError(f"--stage target is disabled: {stage_id}")
            enabled &= dependency_closure({stage_id})
        if until_stage:
            if until_stage not in STAGE_BY_ID:
                raise RuntimeError(f"unknown --until stage: {until_stage}")
            if until_stage not in enabled:
                raise RuntimeError(f"--until target is disabled: {until_stage}")
        selected: list[Stage] = []
        for stage in STAGES:
            if stage.stage_id in enabled:
                selected.append(stage)
            if until_stage and stage.stage_id == until_stage:
                break
        return selected

    def plan(self, stage_id: str | None = None, until_stage: str | None = None) -> list[str]:

        return [stage.stage_id for stage in self._selected_stages(stage_id, until_stage)]

    @staticmethod
    def _should_auto_retry(
        entry: dict[str, Any], failure_class: str, policy: dict[str, Any]
    ) -> bool:

        if failure_class not in policy["on"]:
            return False
        return int(entry.get("failure_attempts", 0)) < policy["max_attempts"]

    def _await_backoff(
        self,
        state: dict[str, Any],
        entry: dict[str, Any],
        failure_class: str,
        policy: dict[str, Any],
        attempt: int,
    ) -> None:

        backoff = policy["backoff_seconds"]
        entry["summary"] = (
            f"auto-retrying after {failure_class} failure "
            f"(attempt {attempt}/{policy['max_attempts']}); backoff {backoff}s"
        )
        self.store.save(state)
        if backoff > 0:
            time.sleep(backoff)

    def _supervisor_attempts_exhausted(self, entry: dict[str, Any]) -> bool:

        cap = int(self.config.supervisor.get("max_attempts", 5))
        return int(entry.get("supervisor_attempts", 0)) >= cap

    def _on_expert_interrupt(self, signum: int, frame: Any) -> None:

        self._expert_interrupt_pending = True

    @contextmanager
    def _expert_signal_handler(self) -> Iterator[None]:

        try:
            previous = signal.signal(signal.SIGUSR1, self._on_expert_interrupt)
        except (ValueError, OSError, AttributeError):
            yield
            return
        expert_interrupt.write_support_marker(self.config, os.getpid())
        try:
            yield
        finally:
            expert_interrupt.clear_support_marker(self.config)
            try:
                signal.signal(signal.SIGUSR1, previous)
            except (ValueError, OSError, AttributeError):
                pass

    def _drain_expert_inbox(
        self, state: dict[str, Any], upcoming_stage_id: str | None
    ) -> bool:

        entries = expert_interrupt.read_inbox(self.config)
        self._expert_interrupt_pending = False
        if not entries:
            return False
        should_stop = False
        state_dirty = False
        for path, inbox_record in entries:
            action = inbox_record.get("requested_action", "note")
            reset_stages: list[str] = []
            if action in ("rollback", "abort"):
                reset_stages = expert_interrupt.apply_rollback(
                    self.config, state, inbox_record, expert_interrupt.guidance_log_path(self.config)
                )
                action_taken = "rolled_back" if action == "rollback" else "aborted"
                should_stop = True
                state_dirty = True
            elif action == "stop":
                action_taken = "stopped"
                should_stop = True
            else:
                action_taken = "logged_continued"
            guidance = expert_interrupt.build_guidance_record(
                self.config,
                state,
                inbox_record,
                upcoming_stage_id=upcoming_stage_id,
                action_taken=action_taken,
                reset_stages=reset_stages,
            )
            expert_interrupt.append_guidance_log(self.config, guidance)
            try:
                path.unlink()
            except OSError:
                pass
        if state_dirty:
            self.store.save(state)
        return should_stop

    def _pending_abort_record(self, stage_id: str) -> dict[str, Any] | None:

        for _path, record in expert_interrupt.read_inbox(self.config):
            if record.get("requested_action") != "abort":
                continue
            if record.get("rollback_to") == stage_id:
                return record
        return None

    def _run_stage_attempt(
        self,
        stage: Stage,
        context: dict[str, Any],
        attempt: int,
        recovery: bool,
    ) -> AgentResult:

        stop_watch = threading.Event()

        def _watch() -> None:
            while not stop_watch.wait(_ABORT_WATCH_POLL_SECONDS):
                try:
                    if self._pending_abort_record(stage.stage_id) is not None:
                        self.executor.request_abort()
                        return
                except Exception:
                    continue

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        try:
            return self.executor.run(stage, context, attempt, recovery)
        finally:
            stop_watch.set()
            watcher.join(timeout=_ABORT_WATCH_POLL_SECONDS * 2)

    def _consume_abort(
        self, state: dict[str, Any], stage_id: str
    ) -> list[str]:

        reset_stages: list[str] = []
        for path, record in expert_interrupt.read_inbox(self.config):
            if record.get("requested_action") != "abort":
                continue
            if record.get("rollback_to") != stage_id:
                continue
            reset_stages = expert_interrupt.apply_rollback(
                self.config,
                state,
                record,
                expert_interrupt.guidance_log_path(self.config),
            )
            guidance = expert_interrupt.build_guidance_record(
                self.config,
                state,
                record,
                upcoming_stage_id=stage_id,
                action_taken="aborted",
                reset_stages=reset_stages,
            )
            expert_interrupt.append_guidance_log(self.config, guidance)
            try:
                path.unlink()
            except OSError:
                pass
            break
        self._expert_interrupt_pending = False
        self.store.save(state)
        return reset_stages

    def _resolve_stop(
        self,
        state: dict[str, Any],
        entry: dict[str, Any],
        stage: Stage,
        attempt: int,
    ) -> str | None:

        if self.supervisor is None:
            return None
        if self._supervisor_attempts_exhausted(entry):
            entry["supervisor_exhausted"] = True
            self.store.save(state)
            return None

        external_job_stage = stage.stage_id in EXTERNAL_JOB_STAGES
        decision: SupervisorDecision = self.supervisor.diagnose(
            stage, entry, state, external_job_stage=external_job_stage
        )
        entry["supervisor_attempts"] = int(entry.get("supervisor_attempts", 0)) + 1
        entry["supervisor_decision"] = {
            "action": decision.action,
            "reason": decision.reason,
            "root_cause_class": decision.root_cause_class,
            "resubmit_external_job": decision.resubmit_external_job,
            "attempt": attempt,
        }
        self.store.save(state)

        if decision.action == "skip":
            if not stage.allow_agent_skip:
                entry["supervisor_decision"]["downgraded"] = "skip_not_permitted"
                self.store.save(state)
                return None
            return "skip"

        if decision.action == "retry":
            if external_job_stage and self._external_submission_exists(stage):
                if decision.resubmit_external_job and not self.config.supervisor.get(
                    "allow_external_resubmit"
                ):
                    entry["supervisor_decision"]["downgraded"] = "resubmit_forbidden"
                    self.store.save(state)
                    return None
            return "retry"

        return None

    def _external_submission_exists(self, stage: Stage) -> bool:

        results = self.config.iteration_root / "results"
        if stage.stage_id == "sft_runner":
            return (results / "train_submission.json").is_file()
        if stage.stage_id == "self_eval_runner":
            self_eval_dir = results / "self_eval"
            return self_eval_dir.is_dir() and any(self_eval_dir.iterdir())
        return False

    def _iteration_routing(self, state: dict[str, Any]) -> set[str] | None:

        plan_entry = state["stages"].get("experiment_plan")
        if not plan_entry or plan_entry.get("status") not in TERMINAL_SUCCESS:
            return None
        plan_path = plan_entry.get("outputs", {}).get("iteration_plan")
        if not isinstance(plan_path, str) or not plan_path:
            return None
        routing_path = Path(plan_path).parent / "iteration_routing.json"
        if not routing_path.is_file():
            return None
        try:
            data = json.loads(routing_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        run_stages = data.get("run_stages")
        if not isinstance(run_stages, list) or not all(
            isinstance(item, str) for item in run_stages
        ):
            return None
        return set(run_stages)

    def _iteration_terminate(self, state: dict[str, Any]) -> bool:

        plan_entry = state["stages"].get("experiment_plan")
        if not plan_entry or plan_entry.get("status") not in TERMINAL_SUCCESS:
            return False
        plan_path = plan_entry.get("outputs", {}).get("iteration_plan")
        if not isinstance(plan_path, str) or not plan_path:
            return False
        routing_path = Path(plan_path).parent / "iteration_routing.json"
        if not routing_path.is_file():
            return False
        try:
            data = json.loads(routing_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        return data.get("terminate_campaign") is True

    def _validate_routing_binding(
        self, run_set: set[str], enabled: set[str]
    ) -> str | None:

        routable_enabled = enabled & set(ROUTABLE_STAGE_IDS)
        skip_set = routable_enabled - run_set
        if "sft_runner" in run_set and "sft_data_validator" in skip_set:
            return (
                "unsafe routing: sft_runner requires sft_data_validator this "
                "iteration (training must validate its data)"
            )
        return None

    def _synthesize_skip_outputs(self, stage: Stage) -> dict[str, str]:

        results_dir = self.config.iteration_root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, str] = {}
        for name in stage.required_outputs:
            if name == "dataset":
                stub_path = results_dir / f"{stage.stage_id}.{name}.skipped.jsonl"
                fd_path = stub_path.with_suffix(stub_path.suffix + ".tmp")
                fd_path.write_text("", encoding="utf-8")
                os.replace(fd_path, stub_path)
            else:
                stub_path = results_dir / f"{stage.stage_id}.{name}.skipped.json"
                atomic_write_json(
                    stub_path,
                    {
                        "skipped": True,
                        "stage": stage.stage_id,
                        "output": name,
                        "reason": PLAN_SKIP_SUMMARY,
                    },
                )
            resolved = _owned_path(
                self.config, str(stub_path), stage.allowed_output_scopes
            )
            outputs[name] = str(resolved)
        return outputs

    def _mark_supervisor_skip(self, state: dict[str, Any], entry: dict[str, Any]) -> None:

        entry.update(
            {
                "status": "skipped",
                "completed_at": utc_now(),
                "summary": "supervisor skipped stage: "
                + str(entry.get("supervisor_decision", {}).get("reason", "")),
                "failure_class": "none",
            }
        )
        self.store.save(state)

    def run(
        self,
        stage_id: str | None = None,
        until_stage: str | None = None,
        retry_failed: bool = False,
        retry_blocked: bool = False,
        retry_stage: str | None = None,
    ) -> tuple[str, dict[str, Any]]:

        if retry_stage is not None and retry_stage not in STAGE_BY_ID:
            raise RuntimeError(f"unknown --retry-stage target: {retry_stage}")

        self.config.campaign_root.mkdir(parents=True, exist_ok=True)
        self.config.iteration_root.mkdir(parents=True, exist_ok=True)
        ensure_skills_snapshot(self.config)
        provision_skills(self.config)
        lock_path = self.config.iteration_root / ".pipeline" / "run.lock"
        with RunLock(lock_path), self._expert_signal_handler():
            state = self.store.load_or_create()
            self.store.save(state)
            selected_stages = self._selected_stages(stage_id, until_stage)
            for stage in selected_stages:
                if self._drain_expert_inbox(state, stage.stage_id):
                    return HALTED_BY_EXPERT, state
                entry = state["stages"][stage.stage_id]
                current = entry["status"]
                if current in TERMINAL_SUCCESS:
                    continue
                stage_retry_requested = retry_stage == stage.stage_id
                if current == "failed" and not (retry_failed or stage_retry_requested):
                    return "failed", state
                if current == "blocked" and not (retry_blocked or stage_retry_requested):
                    return "blocked", state

                unsatisfied = [
                    dependency
                    for dependency in stage.dependencies
                    if state["stages"][dependency]["status"] not in TERMINAL_SUCCESS
                ]
                if unsatisfied:
                    entry.update(
                        {
                            "status": "blocked",
                            "summary": f"unsatisfied dependencies: {', '.join(unsatisfied)}",
                            "completed_at": utc_now(),
                            "failure_class": "input",
                        }
                    )
                    self.store.save(state)
                    return "blocked", state

                run_set = self._iteration_routing(state)
                if run_set is not None and stage.routable:
                    routable_enabled = set(self.config.enabled_stages) & set(
                        ROUTABLE_STAGE_IDS
                    )
                    if (
                        routable_enabled
                        and not (run_set & routable_enabled)
                        and not self._iteration_terminate(state)
                    ):
                        entry.update(
                            {
                                "status": "blocked",
                                "summary": (
                                    "empty iteration routing: a round must run at "
                                    "least eval-only (self_eval_runner) or set "
                                    "terminate_campaign:true to end the campaign"
                                ),
                                "completed_at": utc_now(),
                                "failure_class": "input",
                            }
                        )
                        self.store.save(state)
                        return "blocked", state
                    if stage.stage_id == "sft_runner":
                        binding_error = self._validate_routing_binding(
                            run_set, set(self.config.enabled_stages)
                        )
                        if binding_error:
                            entry.update(
                                {
                                    "status": "blocked",
                                    "summary": binding_error,
                                    "completed_at": utc_now(),
                                    "failure_class": "input",
                                }
                            )
                            self.store.save(state)
                            return "blocked", state
                    if stage.stage_id not in run_set:
                        entry.update(
                            {
                                "status": "skipped",
                                "completed_at": utc_now(),
                                "summary": PLAN_SKIP_SUMMARY,
                                "failure_class": "none",
                                "outputs": self._synthesize_skip_outputs(stage),
                                "artifacts": [],
                            }
                        )
                        self.store.save(state)
                        continue

                if (
                    stage.stage_id == "sft_runner"
                    and current in {"running", "waiting"}
                    and entry["attempts"] > 0
                    and (
                        self.config.iteration_root / "results" / "train_submission.json"
                    ).is_file()
                ):
                    monitor_decided = None
                    monitor_return_status: str | None = None
                    while True:
                        monitored = self.train_monitor.poll()
                        output_paths: dict[str, str] = {}
                        if monitored.status == "succeeded":
                            if set(monitored.outputs) != set(stage.required_outputs):
                                raise StageContractError(
                                    "lightweight train monitor did not publish the complete output contract"
                                )
                            output_paths = {
                                name: str(_owned_path(self.config, path, stage.allowed_output_scopes))
                                for name, path in monitored.outputs.items()
                            }
                        elif monitored.outputs:
                            raise StageContractError(
                                "non-terminal lightweight train monitor result published outputs"
                            )
                        artifacts = [
                            str(
                                _owned_path(
                                    self.config,
                                    path,
                                    ("iteration", "campaign_logs", "campaign_memory"),
                                )
                            )
                            for path in dict.fromkeys(monitored.artifacts)
                        ]
                        entry.update(
                            {
                                "status": monitored.status,
                                "completed_at": utc_now(),
                                "summary": monitored.summary,
                                "outputs": output_paths,
                                "artifacts": artifacts,
                                "metrics": monitored.metrics,
                                "next_actions": monitored.next_actions,
                                "failure_class": monitored.failure_class,
                                "monitor": "lightweight",
                            }
                        )
                        self.store.save(state)
                        if monitored.status == "failed":
                            resolution = self._resolve_stop(state, entry, stage, entry["attempts"])
                            if resolution == "retry":
                                backoff = int(self.config.supervisor.get("backoff_seconds", 30))
                                if backoff > 0:
                                    time.sleep(backoff)
                                continue
                            if resolution == "skip":
                                monitor_decided = "skip"
                                break
                            monitor_return_status = "failed"
                            break
                        if monitored.status in STOP_STATUSES:
                            monitor_return_status = monitored.status
                            break
                        monitor_decided = "advance"
                        break
                    if monitor_return_status is not None:
                        return monitor_return_status, state
                    if monitor_decided == "skip":
                        self._mark_supervisor_skip(state, entry)
                    continue

                retry_policy = self.config.stage_retry_policy(stage.stage_id)
                while True:
                    recovery = (
                        current in {"running", "waiting", "failed", "blocked"}
                        or entry["attempts"] > 0
                    )
                    entry["attempts"] += 1
                    attempt = entry["attempts"]
                    entry.update(
                        {
                            "status": "running",
                            "started_at": utc_now(),
                            "summary": f"agent attempt {attempt} running",
                        }
                    )
                    self.store.save(state)
                    context = build_context(self.config, state, stage, attempt)
                    try:
                        result = self._run_stage_attempt(
                            stage, context, attempt, recovery
                        )
                    except AbortRequested:
                        self._consume_abort(state, stage.stage_id)
                        return HALTED_BY_EXPERT, state
                    try:
                        output, output_paths, artifacts = validate_agent_output(
                            self.config, stage, result
                        )
                    except StageContractError as exc:
                        contract_failure_class = (
                            getattr(result, "failure_class_hint", None) or "agent"
                        )
                        if contract_failure_class not in FAILURE_CLASSES:
                            contract_failure_class = "agent"
                        entry["failure_attempts"] = (
                            int(entry.get("failure_attempts", 0)) + 1
                        )
                        entry.update(
                            {
                                "status": "failed",
                                "completed_at": utc_now(),
                                "summary": f"agent contract failure: {exc}",
                                "failure_class": contract_failure_class,
                                "attempt_dir": str(result.attempt_dir),
                                "thread_id": result.thread_id,
                            }
                        )
                        self.store.save(state)
                        if self._should_auto_retry(
                            entry, contract_failure_class, retry_policy
                        ):
                            self._await_backoff(
                                state, entry, contract_failure_class, retry_policy, attempt
                            )
                            continue
                        resolution = self._resolve_stop(state, entry, stage, attempt)
                        if resolution == "retry":
                            self._await_backoff(
                                state, entry, contract_failure_class, retry_policy, attempt
                            )
                            continue
                        if resolution == "skip":
                            self._mark_supervisor_skip(state, entry)
                            break
                        return "failed", state

                    persisted_status = output["status"]
                    if persisted_status == "failed":
                        entry["failure_attempts"] = (
                            int(entry.get("failure_attempts", 0)) + 1
                        )
                    entry.update(
                        {
                            "status": persisted_status,
                            "completed_at": utc_now(),
                            "summary": output["summary"],
                            "outputs": output_paths,
                            "artifacts": artifacts,
                            "metrics": output["metrics"],
                            "next_actions": output["next_actions"],
                            "failure_class": output["failure_class"],
                            "attempt_dir": str(result.attempt_dir),
                            "thread_id": result.thread_id,
                        }
                    )
                    self.store.save(state)
                    if persisted_status == "failed" and self._should_auto_retry(
                        entry, output["failure_class"], retry_policy
                    ):
                        self._await_backoff(
                            state, entry, output["failure_class"], retry_policy, attempt
                        )
                        continue
                    if persisted_status in {"failed", "blocked"}:
                        resolution = self._resolve_stop(state, entry, stage, attempt)
                        if resolution == "retry":
                            self._await_backoff(
                                state, entry, output["failure_class"], retry_policy, attempt
                            )
                            continue
                        if resolution == "skip":
                            self._mark_supervisor_skip(state, entry)
                            break
                    if persisted_status in STOP_STATUSES:
                        return persisted_status, state
                    if persisted_status == "succeeded":
                        expert_interrupt.clear_pending_guidance(
                            self.config, stage.stage_id
                        )
                    break
            final_status = (
                "succeeded"
                if all(
                    state["stages"][stage.stage_id]["status"] in TERMINAL_SUCCESS
                    for stage in selected_stages
                )
                else "pending"
            )
            return final_status, state

    def overall_status(self, state: dict[str, Any]) -> str:

        enabled = [state["stages"][stage_id]["status"] for stage_id in self.config.enabled_stages]
        for status in ("failed", "blocked", "waiting", "running"):
            if status in enabled:
                return status
        return "succeeded" if all(status in TERMINAL_SUCCESS for status in enabled) else "pending"


def doctor(config: PipelineConfig) -> dict[str, Any]:

    checks: list[dict[str, Any]] = []
    binary = config.harness_binary
    if os.sep not in binary:
        executable = shutil.which(binary)
    else:
        binary_path = Path(binary)
        executable = str(binary_path) if binary_path.is_file() and os.access(binary_path, os.X_OK) else None
    checks.append(
        {
            "name": f"{config.harness}_binary",
            "ok": bool(executable),
            "detail": executable or binary,
        }
    )
    required_skills = {"iteration-logger"}
    for stage_id in config.enabled_stages:
        required_skills.update(config.stage_skills(STAGE_BY_ID[stage_id]))
    for name in sorted(required_skills):
        path = config.effective_skills_root / name / "SKILL.md"
        checks.append({"name": f"skill:{name}", "ok": path.is_file(), "detail": str(path)})
    required_environment = config.raw.get("required_environment", [])
    if not isinstance(required_environment, list):
        raise RuntimeError("required_environment must be a list")
    for name in required_environment:
        if not isinstance(name, str):
            raise RuntimeError("required_environment entries must be strings")
        source = "environment" if os.environ.get(name) else None
        checks.append(
            {
                "name": f"env:{name}",
                "ok": source is not None,
                "detail": source or "missing",
            }
        )

    placeholders: list[str] = []

    def find_placeholders(value: Any, prefix: str = "") -> None:

        if isinstance(value, dict):
            for key, child in value.items():
                find_placeholders(child, f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                find_placeholders(child, f"{prefix}[{index}]")
        elif isinstance(value, str) and (
            value.startswith("/absolute/path/")
            or ":/absolute/path/" in value
            or "replace-with-" in value
            or value.startswith("Describe the ")
        ):
            placeholders.append(prefix)

    find_placeholders(config.raw)
    checks.append(
        {
            "name": "config_placeholders",
            "ok": not placeholders,
            "detail": "none" if not placeholders else ", ".join(placeholders),
        }
    )
    return {"ok": all(item["ok"] for item in checks), "checks": checks}

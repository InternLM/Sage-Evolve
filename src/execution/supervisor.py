"""Optional LLM supervisor for stop-state root-cause diagnosis and recovery decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.config import PipelineConfig
from src.core.redaction import redact_text
from src.core.state import atomic_write_json, utc_now
from src.harness.registry import build_executor_for


SUPERVISOR_ACTIONS = ("retry", "skip", "stop")

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(SUPERVISOR_ACTIONS)},
        "reason": {"type": "string"},
        "root_cause_class": {
            "type": "string",
            "enum": [
                "environment",
                "adapter",
                "infrastructure",
                "scheduling",
                "agent",
                "data",
                "training",
                "evaluation",
                "input",
                "evidence",
                "unknown",
            ],
        },
        "resubmit_external_job": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": ["action", "reason", "root_cause_class"],
    "additionalProperties": False,
}

_MAX_REASON_CHARS = 2000
_MAX_EVIDENCE_CHARS = 20000


@dataclass(frozen=True)
class SupervisorDecision:

    action: str
    reason: str
    root_cause_class: str = "unknown"
    resubmit_external_job: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if self.action not in SUPERVISOR_ACTIONS:
            raise ValueError(f"invalid supervisor action: {self.action!r}")


@dataclass
class SupervisorEvidence:

    stage_id: str
    attempt: int
    failure_class: str
    stage_summary: str
    attempt_dir: str | None
    evidence_files: dict[str, str] = field(default_factory=dict)
    state_snapshot: dict[str, Any] = field(default_factory=dict)
    prior_decisions: list[dict[str, Any]] = field(default_factory=list)


def decision_log_path(config: PipelineConfig) -> Path:

    return config.campaign_root / "logs" / "supervisor_decisions.jsonl"


def read_prior_decisions(config: PipelineConfig, limit: int = 200) -> list[dict[str, Any]]:

    path = decision_log_path(config)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return records[-limit:]


def append_decision_log(
    config: PipelineConfig,
    evidence: SupervisorEvidence,
    decision: SupervisorDecision,
) -> None:

    path = decision_log_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": utc_now(),
        "iteration_id": config.iteration_id,
        "stage_id": evidence.stage_id,
        "attempt": evidence.attempt,
        "failure_class": evidence.failure_class,
        "action": decision.action,
        "root_cause_class": decision.root_cause_class,
        "reason": redact_text(decision.reason[:_MAX_REASON_CHARS]),
        "resubmit_external_job": decision.resubmit_external_job,
        "evidence_files": sorted(evidence.evidence_files),
    }
    line = json.dumps(record, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _read_truncated(path: Path, limit: int = _MAX_EVIDENCE_CHARS) -> str | None:

    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if len(text) > limit:
        text = "…(truncated head)\n" + text[-limit:]
    return redact_text(text)


def gather_evidence(
    config: PipelineConfig,
    stage_id: str,
    entry: dict[str, Any],
    state: dict[str, Any],
) -> SupervisorEvidence:

    attempt_dir_value = entry.get("attempt_dir")
    evidence_files: dict[str, str] = {}
    if isinstance(attempt_dir_value, str) and attempt_dir_value:
        attempt_dir = Path(attempt_dir_value)
        names = [
            "agent_stderr.log",
            "final_output.json",
            "agent_events.jsonl",
            "agent_transcript.jsonl",
        ]
        names.extend(
            sorted(
                path.name
                for path in attempt_dir.glob("agent_stdout.*")
                if ".capacity_retry_" not in path.name
            )
        )
        for name in names:
            content = _read_truncated(attempt_dir / name)
            if content is not None:
                evidence_files[name] = content

    state_snapshot = {
        "iteration_id": state.get("iteration_id"),
        "stages": {
            sid: {
                "status": s.get("status"),
                "attempts": s.get("attempts"),
                "failure_class": s.get("failure_class"),
                "summary": s.get("summary"),
            }
            for sid, s in state.get("stages", {}).items()
        },
    }

    return SupervisorEvidence(
        stage_id=stage_id,
        attempt=int(entry.get("attempts", 0)),
        failure_class=str(entry.get("failure_class", "unknown")),
        stage_summary=str(entry.get("summary", "")),
        attempt_dir=attempt_dir_value if isinstance(attempt_dir_value, str) else None,
        evidence_files=evidence_files,
        state_snapshot=state_snapshot,
        prior_decisions=read_prior_decisions(config),
    )


def build_supervisor_prompt(
    config: PipelineConfig,
    evidence: SupervisorEvidence,
    *,
    external_job_stage: bool,
    allow_external_resubmit: bool,
) -> str:

    payload = {
        "stage_id": evidence.stage_id,
        "attempt": evidence.attempt,
        "engine_failure_class": evidence.failure_class,
        "stage_summary": evidence.stage_summary,
        "attempt_dir": evidence.attempt_dir,
        "state_snapshot": evidence.state_snapshot,
        "prior_supervisor_decisions": evidence.prior_decisions,
        "evidence_files": evidence.evidence_files,
    }
    payload_json = json.dumps(payload, ensure_ascii=False, indent=2)
    external_note = (
        "This stage submits an EXPENSIVE external job (training/evaluation). A prior "
        "submission may already exist on disk. Choosing `retry` re-enters the stage to "
        "MONITOR/HARVEST the existing job; it must NOT submit a duplicate. Only set "
        "`resubmit_external_job=true` when the evidence proves no usable job exists and a "
        "fresh submission is truly required"
        + (
            "; the campaign currently ALLOWS an explicit resubmission when you justify it."
            if allow_external_resubmit
            else ", but the campaign currently FORBIDS resubmission, so the engine will refuse it — prefer `stop` and defer to a human instead."
        )
        if external_job_stage
        else "This stage has no external-job side effects; `retry` simply re-runs the agent."
    )
    return f"""You are the pipeline supervisor for an auditable training self-evolution pipeline.

A stage reached a stop state (failed or blocked) and the deterministic engine retry
policy declined to auto-retry it. Diagnose the ROOT CAUSE from the evidence and decide
exactly one action: retry, skip, or stop.

Explicitly load and follow $sage-evolve-pipeline (supervisor decision contract). You
are NOT executing the stage's own skill; you are the orchestration authority deciding what
the engine should do next.

Decision rubric:
- `retry`: the failure is an environment/adapter/infrastructure/scheduling issue, OR an
  agent-judgment mistake (e.g. wrong artifact-path notation, transient tool error) that a
  fresh attempt with the same frozen inputs can plausibly fix. Re-running must be safe.
- `skip`: the stage is non-essential for this iteration's hypothesis and the pipeline can still
  produce a valid result without it. Only choose this when the stage contract permits skip.
- `stop`: the failure is scientific/data-integrity, requires new inputs or a config change,
  or is ambiguous enough that a human must review. When in doubt, STOP — never gamble on an
  expensive or irreversible retry.

{external_note}

Use `prior_supervisor_decisions` as cross-round memory: do not loop on a decision that has
already been tried and failed for the same root cause; escalate to `stop` instead.

Evidence (JSON; already redacted and truncated):
{payload_json}

Return ONLY the structured decision conforming to the supplied JSON schema. `reason` must
cite the specific evidence that determined the root cause. Never print credentials.
"""


class Supervisor:

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.settings = config.supervisor
        self.harness = self.settings.get("harness") or config.harness


    def _attempt_dir(self, stage_id: str) -> Path:
        base = (
            self.config.iteration_root
            / ".pipeline"
            / "stages"
            / "_supervisor"
            / stage_id
        )
        base.mkdir(parents=True, exist_ok=True)
        existing = [p for p in base.glob("attempt_*") if p.is_dir()]
        attempt = len(existing) + 1
        attempt_dir = base / f"attempt_{attempt:03d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        return attempt_dir

    def _invoke_backend(self, prompt: str, attempt_dir: Path) -> dict[str, Any] | None:

        executor = build_executor_for(self.harness, self.config)
        harness_cfg = self.config.harness_configs[self.harness]
        result = executor.run_oneshot(
            prompt,
            DECISION_SCHEMA,
            attempt_dir,
            timeout_seconds=int(harness_cfg["stage_timeout_seconds"]),
            model=self.settings.get("model") or harness_cfg.get("model"),
        )
        return result.output


    def diagnose(
        self,
        stage,
        entry: dict[str, Any],
        state: dict[str, Any],
        *,
        external_job_stage: bool,
    ) -> SupervisorDecision:

        evidence = gather_evidence(self.config, stage.stage_id, entry, state)
        prompt = build_supervisor_prompt(
            self.config,
            evidence,
            external_job_stage=external_job_stage,
            allow_external_resubmit=bool(self.settings.get("allow_external_resubmit")),
        )
        attempt_dir = self._attempt_dir(stage.stage_id)
        (attempt_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        try:
            output = self._invoke_backend(prompt, attempt_dir)
        except Exception:
            output = None

        decision = _decision_from_output(output)
        atomic_write_json(
            attempt_dir / "decision.json",
            {
                "action": decision.action,
                "reason": decision.reason,
                "root_cause_class": decision.root_cause_class,
                "resubmit_external_job": decision.resubmit_external_job,
                "notes": decision.notes,
                "raw_output": output,
            },
        )
        append_decision_log(self.config, evidence, decision)
        return decision


def _decision_from_output(output: dict[str, Any] | None) -> SupervisorDecision:

    if not isinstance(output, dict):
        return SupervisorDecision(
            action="stop",
            reason="supervisor produced no parsable decision; defaulting to stop for human review",
            root_cause_class="unknown",
        )
    action = output.get("action")
    if action not in SUPERVISOR_ACTIONS:
        return SupervisorDecision(
            action="stop",
            reason=f"supervisor returned invalid action {action!r}; defaulting to stop",
            root_cause_class="unknown",
        )
    return SupervisorDecision(
        action=action,
        reason=str(output.get("reason", "")),
        root_cause_class=str(output.get("root_cause_class", "unknown")),
        resubmit_external_job=bool(output.get("resubmit_external_job", False)),
        notes=str(output.get("notes", "")),
    )

#!/usr/bin/env python3
"""Append or update one evidence-backed node in an experiment lineage ledger."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import uuid
from pathlib import Path
from typing import Any

from record_memory import json_object, redact, utc_now, validate_id


RELATIONS = ("root", "child", "control", "replication", "retry")
STATUSES = ("planned", "running", "completed", "failed", "invalid")
RESULTS = (
    "pending",
    "baseline",
    "improved",
    "regressed",
    "neutral",
    "inconclusive",
    "operational_failure",
)
FAILURE_CLASSES = (
    "none",
    "hypothesis",
    "attribution",
    "data_evidence",
    "training_infrastructure",
    "evaluation_infrastructure",
    "scheduling",
)
TRANSITIONS = {
    "planned": set(STATUSES),
    "running": {"running", "completed", "failed", "invalid"},
    "completed": {"completed"},
    "failed": {"failed"},
    "invalid": {"invalid"},
}


def read_events(handle: Any, path: Path) -> list[dict[str, Any]]:
    handle.seek(0)
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
        if not isinstance(event, dict):
            raise SystemExit(f"experiment event is not an object at {path}:{line_number}")
        events.append(event)
    return events


def latest_nodes(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for event in events:
        experiment_id = str(event.get("experiment_id", ""))
        if not experiment_id:
            raise SystemExit("experiment event is missing experiment_id")
        latest[experiment_id] = event
    return latest


def merged_unique(previous: list[Any], additions: list[Any]) -> list[str]:
    return sorted({str(value) for value in previous + additions if str(value)})


def immutable_value(
    previous: dict[str, Any], key: str, supplied: Any, default: Any = None
) -> Any:
    old = previous.get(key, default)
    if supplied is not None and supplied != old:
        raise SystemExit(f"cannot change immutable {key}: {old!r} != {supplied!r}")
    return old


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--parent-experiment-id")
    parser.add_argument("--relation", choices=RELATIONS)
    parser.add_argument("--status", required=True, choices=STATUSES)
    parser.add_argument("--result", choices=RESULTS)
    parser.add_argument("--hypothesis")
    parser.add_argument("--change-summary")
    parser.add_argument("--changed-variable", action="append")
    parser.add_argument("--evidence", action="append", required=True)
    parser.add_argument("--parent-comparison-evidence", action="append", default=[])
    parser.add_argument("--analysis-evidence", action="append", default=[])
    parser.add_argument("--metrics-json", type=json_object, default={})
    parser.add_argument("--failure-class", choices=FAILURE_CLASSES)
    parser.add_argument("--recorded-at")
    args = parser.parse_args()

    experiment_id = validate_id(args.experiment_id, "experiment id")
    parent_id = (
        validate_id(args.parent_experiment_id, "parent experiment id")
        if args.parent_experiment_id
        else None
    )
    if parent_id == experiment_id:
        raise SystemExit("an experiment cannot be its own parent")

    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "memory" / "experiments.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        events = read_events(handle, path)
        latest = latest_nodes(events)
        previous = latest.get(experiment_id)

        if previous is None:
            if args.relation is None:
                raise SystemExit("--relation is required for a new experiment")
            relation = args.relation
            if relation == "root":
                if parent_id is not None:
                    raise SystemExit("a root experiment cannot have a parent")
                if any(node.get("relation") == "root" for node in latest.values()):
                    raise SystemExit("the campaign already has a root experiment")
            else:
                if parent_id is None:
                    raise SystemExit("every non-root experiment requires --parent-experiment-id")
                if parent_id not in latest:
                    raise SystemExit(f"unknown parent experiment: {parent_id}")
            hypothesis = args.hypothesis or ""
            change_summary = args.change_summary or ""
            changed_variables = sorted(set(args.changed_variable or []))
            if not change_summary:
                raise SystemExit("--change-summary is required for a new experiment")
            if relation in {"child", "control"} and not changed_variables:
                raise SystemExit(f"a {relation} experiment requires --changed-variable")
            if relation in {"child", "control", "replication"} and not hypothesis:
                raise SystemExit(f"a {relation} experiment requires --hypothesis")
            if relation in {"retry", "replication"} and changed_variables:
                raise SystemExit(f"a {relation} experiment cannot change scientific variables")
            created_at = args.recorded_at or utc_now()
            version = 1
            prior_evidence: list[Any] = []
            prior_parent_comparison: list[Any] = []
            prior_analysis: list[Any] = []
            prior_metrics: dict[str, Any] = {}
            result = args.result or "pending"
            failure_class = args.failure_class or "none"
        else:
            relation = immutable_value(previous, "relation", args.relation)
            parent_id = immutable_value(
                previous, "parent_experiment_id", parent_id
            )
            hypothesis = immutable_value(previous, "hypothesis", args.hypothesis, "")
            change_summary = immutable_value(
                previous, "change_summary", args.change_summary, ""
            )
            supplied_variables = (
                sorted(set(args.changed_variable))
                if args.changed_variable is not None
                else None
            )
            changed_variables = immutable_value(
                previous, "changed_variables", supplied_variables, []
            )
            previous_status = str(previous.get("status"))
            if args.status not in TRANSITIONS.get(previous_status, set()):
                raise SystemExit(
                    f"invalid status transition: {previous_status} -> {args.status}"
                )
            created_at = str(previous.get("created_at"))
            version = int(previous.get("version", 1)) + 1
            prior_evidence = list(previous.get("evidence", []))
            prior_parent_comparison = list(
                previous.get("parent_comparison_evidence", [])
            )
            prior_analysis = list(previous.get("analysis_evidence", []))
            prior_metrics = dict(previous.get("metrics", {}))
            result = args.result or str(previous.get("result", "pending"))
            failure_class = args.failure_class or str(
                previous.get("failure_class", "none")
            )

        if args.status == "completed" and result == "pending":
            raise SystemExit("a completed experiment requires a non-pending --result")
        if args.status in {"failed", "invalid"} and failure_class == "none":
            raise SystemExit(f"status {args.status} requires --failure-class")
        if result == "operational_failure" and failure_class == "none":
            raise SystemExit("operational_failure requires --failure-class")

        metrics = {**prior_metrics, **args.metrics_json}
        event = redact(
            {
                "schema_version": "1.0",
                "event_id": f"exp-event-{uuid.uuid4().hex}",
                "recorded_at": args.recorded_at or utc_now(),
                "created_at": created_at,
                "campaign_id": root.name,
                "experiment_id": experiment_id,
                "parent_experiment_id": parent_id,
                "relation": relation,
                "version": version,
                "status": args.status,
                "result": result,
                "hypothesis": hypothesis,
                "change_summary": change_summary,
                "changed_variables": changed_variables,
                "failure_class": failure_class,
                "metrics": metrics,
                "evidence": merged_unique(prior_evidence, args.evidence),
                "parent_comparison_evidence": merged_unique(
                    prior_parent_comparison, args.parent_comparison_evidence
                ),
                "analysis_evidence": merged_unique(
                    prior_analysis, args.analysis_evidence
                ),
            }
        )
        handle.seek(0, os.SEEK_END)
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    print(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "version": version,
                "ledger": str(path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

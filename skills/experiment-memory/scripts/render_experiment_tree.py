#!/usr/bin/env python3
"""Render an experiment lineage tree and audit design gaps from its JSONL ledger."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_latest(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    latest: dict[str, dict[str, Any]] = {}
    first_order: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(event, dict) or not event.get("experiment_id"):
                raise SystemExit(f"invalid experiment event at {path}:{line_number}")
            experiment_id = str(event["experiment_id"])
            first_order.setdefault(experiment_id, len(first_order))
            latest[experiment_id] = event
    return latest, first_order


def warning(code: str, experiment_id: str, message: str) -> dict[str, str]:
    return {"code": code, "experiment_id": experiment_id, "message": message}


def audit(
    nodes: dict[str, dict[str, Any]], children: dict[str, list[str]]
) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    roots = [key for key, node in nodes.items() if node.get("relation") == "root"]
    if len(roots) != 1:
        warnings.append(
            warning(
                "root_count",
                "campaign",
                f"expected exactly one root experiment, found {len(roots)}",
            )
        )

    for experiment_id, node in nodes.items():
        relation = str(node.get("relation", ""))
        parent_id = node.get("parent_experiment_id")
        changed = list(node.get("changed_variables", []))
        status = str(node.get("status", ""))
        result = str(node.get("result", "pending"))
        if relation != "root" and parent_id not in nodes:
            warnings.append(
                warning("orphan", experiment_id, f"parent {parent_id!r} is missing")
            )
        if relation in {"child", "control"} and len(changed) > 1:
            related_controls = list(children.get(experiment_id, []))
            if parent_id in nodes:
                related_controls.extend(children.get(str(parent_id), []))
            control_children = [
                child_id
                for child_id in related_controls
                if child_id != experiment_id
                if nodes[child_id].get("relation") == "control"
                and nodes[child_id].get("status") == "completed"
            ]
            if not control_children:
                warnings.append(
                    warning(
                        "attribution_risk",
                        experiment_id,
                        "multiple variables changed without a completed orthogonal control branch",
                    )
                )
        if relation in {"retry", "replication"} and changed:
            warnings.append(
                warning(
                    "relation_misuse",
                    experiment_id,
                    f"{relation} changes scientific variables: {', '.join(changed)}",
                )
            )
        if status == "completed" and result == "pending":
            warnings.append(
                warning("missing_result", experiment_id, "completed node has no result")
            )
        if (
            status == "completed"
            and relation not in {"root", "retry"}
            and not node.get("parent_comparison_evidence")
        ):
            warnings.append(
                warning(
                    "missing_parent_comparison",
                    experiment_id,
                    "completed scientific node lacks direct-parent comparison evidence",
                )
            )
        if result in {"improved", "regressed", "neutral", "inconclusive"} and not node.get(
            "analysis_evidence"
        ):
            warnings.append(
                warning(
                    "missing_analysis",
                    experiment_id,
                    f"result {result} lacks analysis evidence",
                )
            )
        if status in {"failed", "invalid"} and node.get("failure_class") == "none":
            warnings.append(
                warning(
                    "unclassified_failure",
                    experiment_id,
                    f"{status} node has no failure classification",
                )
            )
        if status in {"failed", "invalid"} and not node.get("analysis_evidence"):
            warnings.append(
                warning(
                    "failed_branch_missing_analysis",
                    experiment_id,
                    f"{status} branch lacks diagnosis or result-analysis evidence",
                )
            )
        if parent_id in nodes and nodes[str(parent_id)].get("status") in {"failed", "invalid"}:
            warnings.append(
                warning(
                    "weak_parent",
                    experiment_id,
                    f"node descends from {nodes[str(parent_id)].get('status')} parent {parent_id}",
                )
            )
        if result == "improved":
            replicated = any(
                nodes[child_id].get("relation") == "replication"
                and nodes[child_id].get("status") == "completed"
                for child_id in children.get(experiment_id, [])
            )
            if not replicated:
                warnings.append(
                    warning(
                        "unreplicated_improvement",
                        experiment_id,
                        "improvement has no completed replication child",
                    )
                )
    return warnings


def clean(value: Any) -> str:
    return str(value).replace("\n", " ").replace("`", "'")


def node_label(node: dict[str, Any]) -> str:
    changed = ", ".join(str(value) for value in node.get("changed_variables", [])) or "none"
    metrics = json.dumps(node.get("metrics", {}), ensure_ascii=False, sort_keys=True)
    return (
        f"`{clean(node.get('experiment_id'))}` "
        f"[{clean(node.get('status'))}/{clean(node.get('result'))}; "
        f"relation={clean(node.get('relation'))}; changed={clean(changed)}; "
        f"metrics={clean(metrics)}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--markdown-output", type=Path)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    root = args.campaign_root.expanduser().resolve()
    ledger = root / "memory" / "experiments.jsonl"
    if not ledger.is_file():
        raise SystemExit(f"experiment ledger not found: {ledger}")
    nodes, first_order = read_latest(ledger)
    if not nodes:
        raise SystemExit("experiment ledger is empty")

    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []
    for experiment_id, node in nodes.items():
        parent_id = node.get("parent_experiment_id")
        if node.get("relation") == "root" or parent_id not in nodes:
            roots.append(experiment_id)
        else:
            children[str(parent_id)].append(experiment_id)
    for values in children.values():
        values.sort(key=lambda value: first_order[value])
    roots.sort(key=lambda value: first_order[value])
    warnings = audit(nodes, children)

    lines = [
        f"# Experiment Tree: {root.name}",
        "",
        f"- Ledger: `{ledger}`",
        f"- Experiments: {len(nodes)}",
        f"- Design warnings: {len(warnings)}",
        "",
        "## Lineage",
        "",
    ]
    visited: set[str] = set()

    def render(experiment_id: str, depth: int) -> None:
        if experiment_id in visited:
            lines.append("  " * depth + f"- `{experiment_id}` [cycle detected]")
            return
        visited.add(experiment_id)
        lines.append("  " * depth + "- " + node_label(nodes[experiment_id]))
        for child_id in children.get(experiment_id, []):
            render(child_id, depth + 1)

    for root_id in roots:
        render(root_id, 0)
    for experiment_id in sorted(nodes, key=lambda value: first_order[value]):
        if experiment_id not in visited:
            render(experiment_id, 0)

    lines.extend(["", "## Design Gaps And Missing Experiments", ""])
    if warnings:
        lines.extend(["| Code | Experiment | Finding |", "|---|---|---|"])
        for item in warnings:
            lines.append(
                f"| {clean(item['code'])} | `{clean(item['experiment_id'])}` | "
                f"{clean(item['message'])} |"
            )
    else:
        lines.append("No structural design gaps detected from the recorded fields.")
    lines.append("")

    markdown_output = (
        args.markdown_output or root / "memory" / "experiment_tree.md"
    ).expanduser().resolve()
    json_output = (
        args.json_output or root / "memory" / "experiment_tree.json"
    ).expanduser().resolve()
    payload = {
        "schema_version": "1.0",
        "campaign_id": root.name,
        "ledger": str(ledger),
        "roots": roots,
        "nodes": [
            {**nodes[key], "children": children.get(key, [])}
            for key in sorted(nodes, key=lambda value: first_order[value])
        ],
        "warnings": warnings,
    }
    for output, content in (
        (markdown_output, "\n".join(lines)),
        (json_output, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"),
    ):
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, output)
    print(
        json.dumps(
            {
                "markdown": str(markdown_output),
                "json": str(json_output),
                "warnings": len(warnings),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

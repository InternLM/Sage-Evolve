---
name: experiment-plan
description: Create one evidence-backed, minimally confounded next-iteration experiment plan from the current campaign instruction, direct-parent evaluation analysis, experiment tree, and memory index. Use when a pipeline or researcher must verify experiment lineage, freeze a falsifiable hypothesis and the smallest intervention, define controls and acceptance gates, register a planned root or child experiment, and materialize an iteration_plan before data, training, or evaluation work begins.
---

# Experiment Plan

Turn the campaign's current evidence into one executable scientific plan. This
skill plans the next experiment; it does not ingest data, validate datasets,
submit training, deploy models, or run evaluation.

## Pipeline stage (`experiment_plan`)

- **Upstream**: `experiment_memory_update` (`experiment_tree`, `memory_index`).
- **Skills**: `$experiment-plan` (primary) and `$experiment-memory` (append-only
  experiment-ledger registration).
- **Published output**: `iteration_plan`.

Current stage-to-skill mapping:

| Stage ID | Skill(s) | Routable |
| --- | --- | --- |
| `evaluation_results_analyzer` | `$evaluation-results-analyzer` | No |
| `experiment_memory_update` | `$experiment-memory` | No |
| `experiment_plan` | `$experiment-plan`, `$experiment-memory` | No |
| `new_data_public_ingestion` | `$new-data-public-ingestion` | Yes |
| `sft_data_validator` | `$sft-data-validator` | Yes |
| `sft_runner` | `$oss-sft-runner` | Yes |
| `self_eval_runner` | `$oss-eval-runner` | Yes |

## Contract

- Treat the current instruction and `context.json` as authoritative over
  campaign memory.
- Plan exactly one experiment with one stable experiment ID and at most one
  direct parent (only `relation=root` has no parent).
- Freeze one smallest falsifiable intervention. Flag multi-variable changes as
  attribution risks rather than clean ablations.
- Cite concrete evidence for the parent, hypothesis, controls, and acceptance
  gate.
- Keep the plan under `<iteration_root>` and ledgers under
  `<campaign_root>/memory/`.
- Never copy credentials, protected evaluation items, private prompts, raw
  predictions, or large logs into the plan.
- Stop as `blocked` rather than guessing a missing parent, checkpoint,
  evaluation record, hypothesis, or scientific variable.

## Required inputs

Read from `context.json` and its referenced files:

- `campaign_id`, `campaign_root`, `iteration_id`, `iteration_root`,
  `inputs.objective`, and stage instructions.
- Upstream evaluation analysis, `experiment_tree`, and `memory_index` (or
  `<campaign_root>/memory/` when run standalone).
- `iteration.experiment_id` and `iteration.relation`; for a child, also
  `iteration.parent_experiment_id`, `iteration.hypothesis`,
  `iteration.change_summary`, `iteration.changed_variables`,
  `baseline.checkpoint`, and `baseline.eval_record`.
- `pipeline_state` (`state.json`) to check which downstream stages are enabled
  (non-`skipped`).

## Build the plan

1. Verify direct-parent lineage and check that any reused memory entry matches
   the current model, benchmark, evaluation protocol, and data scope.
2. Reconcile the configured hypothesis with the evaluation analysis; block on
   unresolved material contradictions.
3. Freeze the smallest intervention executable by the enabled downstream stages
   in `pipeline_state`. List changed variables separately from fixed controls.
4. Freeze the parent checkpoint, dataset lineage, training controls, evaluation
   protocol, primary metric, protection metrics, and completeness criteria. Do
   not invent numeric thresholds absent from the instruction or evidence.
5. Define the observations that would support, refute, or leave the hypothesis
   unresolved, keeping operational constraints separate from scientific criteria.

## Materialize `iteration_plan`

Write the plan to the path specified by the stage instruction (default:
`<iteration_root>/planning/iteration_plan.md`) with:

1. Campaign, iteration, experiment, relation, and direct-parent identity.
2. Objective and evidence summary.
3. Falsifiable hypothesis.
4. Intervention, changed variables, and selected downstream stages.
5. Frozen controls and immutable input identities.
6. Evaluation protocol, acceptance gate, and protection metrics.
7. Design warnings, operational constraints, and blockers.
8. Expected downstream handoffs and evidence paths.

## Optional engine sidecars

### `iteration_routing.json`

Omit this file to run all enabled stages. Write it as a sibling of
`iteration_plan` only when skipping one or more enabled routable stages this
iteration, or when ending the campaign:

```json
{
  "schema_version": "1.0",
  "run_stages": ["new_data_public_ingestion", "sft_data_validator", "sft_runner", "self_eval_runner"],
  "justification": "evidence-backed reason for selecting these stages",
  "evidence": ["<path or memory-node id>"]
}
```

To end the campaign cleanly (no further iterations):

```json
{
  "schema_version": "1.0",
  "run_stages": [],
  "terminate_campaign": true,
  "termination_reason": "<evidence-backed reason to terminate>",
  "evidence": ["<path or memory-node id>"]
}
```

Routing constraints:

- Choose `run_stages` only from enabled routable stages
  (`new_data_public_ingestion`, `sft_data_validator`, `sft_runner`,
  `self_eval_runner`).
- `run_stages` must be non-empty unless `terminate_campaign` is `true`.
- Including `sft_runner` requires including `sft_data_validator`.
- When training/evaluation are skipped, note that the next iteration carries
  forward the parent `baseline.checkpoint` and `baseline.eval_record`.

### `amendment_proposal.json`

To propose (never auto-apply) a human-confirmed config boundary change, write
`<iteration_root>/planning/amendment_proposal.json` touching only
`pipeline.enabled_stages`, `pipeline.primary_eval_stage`, or
`stages.<id>.instructions`:

```json
{
  "scope": "inplace | next | both",
  "patch": { "pipeline": { "enabled_stages": ["..."] } },
  "rollback_to": "<upstream_stage_id or null>",
  "rationale": "evidence-backed reason for the config change"
}
```

## Register the planned experiment

Use `$experiment-memory` to append the planned experiment node (`status:
planned`) citing `iteration_plan`. Require no parent for `relation=root` and an
existing direct parent for `relation=child`. Never rewrite an existing node
with incompatible lineage or design fields.

## Completion gate

Succeed only when:

- `iteration_plan` exists under `<iteration_root>`;
- the experiment node is registered as `planned` with valid lineage;
- every stage required by the intervention is enabled in `pipeline_state`;
- changed variables, frozen controls, evaluation gates, warnings, and evidence
  paths are all recorded; and
- no unresolved blocker makes the experiment uninterpretable.

Publish only the named output `iteration_plan` (return ledger and memory paths
as supporting artifacts).

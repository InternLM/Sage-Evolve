---
name: experiment-memory
description: Build and maintain persistent, evidence-backed memory plus a parent-linked experiment tree for iterative model and data research. Use when an agent must reconstruct experiment lineage, compare a child with its direct parent, detect confounded designs or missing controls and replications, distill observations and negative results, recover campaign context, prevent repeated failures, or supersede outdated beliefs without treating raw logs as knowledge.
---

# Experiment Memory

Preserve what a campaign has learned. Memory is a compact knowledge layer over
logs and artifacts; it is not a transcript, a replacement for raw evidence, or
permission to import recipes from unrelated campaigns.

## Contract

- Keep memory scoped to one campaign, base model, benchmark, data universe,
  and evaluation protocol unless the instruction explicitly permits transfer.
- Give every scientific experiment one stable ID and exactly one parent;
  permit a missing parent only for the single campaign root/baseline.
- Record the hypothesis and changed variables on the parent-to-child edge.
- Record evidence paths for every entry.
- Separate facts, hypotheses, decisions, lessons, and conclusions.
- Keep the ledger append-only. Supersede or refute old entries; never erase
  history silently.
- Treat incomplete evaluation, infrastructure failure, and scheduler failure
  as operational evidence, not scientific conclusions about a recipe.
- Never store credentials, protected evaluation items, raw predictions,
  private prompts, or large logs in memory.

Read [references/memory-schema.md](references/memory-schema.md) before defining
custom tags, scopes, or lifecycle states.

## Read memory before planning

At campaign start or resume:

1. Read the current task instruction as the source of truth.
2. Read `memory/experiment_tree.md`, its design warnings, `memory/index.md`,
   and the relevant evidence-backed ledger entries.
3. Trace the proposed experiment to its direct parent and inspect siblings,
   failed branches, missing controls, and unresolved replication warnings.
4. Confirm that each reused memory matches the current model, benchmark,
   protocol, data scope, and parent experiment.
5. Ignore or explicitly supersede entries whose scope no longer matches.

Memory informs planning but never overrides the current instruction or fresh
evidence.

## Maintain the experiment tree

Use `memory/experiments.jsonl` as the append-only source of experiment lineage.
Record the root baseline first, then record every new experiment with one
existing parent and an explicit relation:

| Relation | Meaning |
|---|---|
| `root` | The single campaign baseline/root |
| `child` | A scientific intervention relative to the parent |
| `control` | An orthogonal or attribution control |
| `replication` | The same scientific recipe rerun for reproducibility |
| `retry` | The same recipe rerun after an operational failure |

Do not disguise a multi-variable redesign as a clean child, or an
infrastructure retry as a new scientific branch. Start a child before work:

```bash
EXPERIMENT_RECORDER=.agents/skills/experiment-memory/scripts/record_experiment.py
CAMPAIGN_ROOT=/absolute/path/to/experiments/campaign_name

python "${EXPERIMENT_RECORDER}" \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --experiment-id exp-iter-001 \
  --parent-experiment-id exp-baseline \
  --relation child \
  --status planned \
  --hypothesis "Filtering low-quality math trajectories improves the low-tail tasks" \
  --change-summary "Replace the selected low-quality math subset" \
  --changed-variable data.math_subset \
  --evidence iter_001/planning/iteration_plan.md
```

Update the same node after valid training, evaluation, and direct-parent
analysis. Immutable lineage and design fields are inherited when omitted:

```bash
python "${EXPERIMENT_RECORDER}" \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --experiment-id exp-iter-001 \
  --status completed \
  --result improved \
  --metrics-json '{"bbeh_naive_average":39.4,"harmonic_mean":28.3}' \
  --evidence iter_001/results/eval_record.json \
  --parent-comparison-evidence iter_001/analysis/parent_comparison.json \
  --analysis-evidence iter_001/analysis/result_analysis.md
```

The root uses `--relation root`, no parent, and normally finishes with
`--result baseline`. A retry and replication must not change scientific
variables. Failed or invalid nodes require an explicit failure class.

## What to record

Use these entry types:

| Type | Purpose |
|---|---|
| `observation` | Directly measured fact or artifact property |
| `hypothesis` | Testable explanation or expected intervention effect |
| `decision` | Chosen action and evidence-based rationale |
| `conclusion` | Supported interpretation after a valid experiment |
| `lesson` | Reusable process or engineering knowledge |
| `negative_result` | Valid experiment that failed to improve the target |
| `constraint` | Task, resource, data, or protocol boundary |
| `open_question` | Important unresolved uncertainty |

Good memory is precise and falsifiable. Prefer “347 accepted records produced
6 packed optimizer steps under recipe X” over “small data may be weak.”

## Update memory during an iteration

Record an entry only when evidence becomes stable enough to change future
behavior. Typical update points are:

- A source audit establishes a reliable schema or label defect.
- Rollout or verifier results reveal a repeatable failure pattern.
- Training reaches a validated terminal checkpoint.
- Evaluation completes with the required coverage and protocol.
- Analysis compares the candidate with its direct parent or baseline.
- A failure diagnosis yields a reusable infrastructure lesson.

Use the recorder:

```bash
MEMORY=.agents/skills/experiment-memory/scripts/record_memory.py
CAMPAIGN_ROOT=/absolute/path/to/experiments/campaign_name

python "${MEMORY}" \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --iteration iter_001 \
  --experiment-id exp-iter-001 \
  --type observation \
  --status supported \
  --confidence high \
  --statement "The validated training artifact contains 347 records" \
  --evidence experiments/campaign_name/iter_001/results/data_validation.json \
  --scope-json '{"model_family":"35b-a3b","data_recipe":"public-v1"}' \
  --tag data --tag validation
```

The script writes `<campaign_root>/memory/memory.jsonl` and refuses an unknown
`experiment_id`. Provide a stable `--memory-id` when another artifact must
refer to the entry.

## Evidence and confidence

Every entry must cite at least one evidence reference, such as an instruction,
manifest, immutable config, scheduler log, checkpoint record, complete
evaluation report, or analysis artifact.

Use confidence consistently:

- `high`: direct deterministic evidence or replicated valid result.
- `medium`: one valid experiment with plausible attribution.
- `low`: preliminary pattern, partial support, or unresolved confound.

Do not raise confidence merely because an observation appears repeatedly in
Agent prose. Repeated measurements or independent evidence are required.

## Failure memory

Distinguish scientific and operational outcomes:

- A hypothesis failure may become a `negative_result` after valid training and
  complete evaluation.
- A data-label defect may become an `observation` and reusable `lesson`.
- OOM, NCCL, missing config, network, queue, and scorer failures become
  operational `lesson` entries only after diagnosis.
- Retrying the same recipe after infrastructure repair does not create a new
  scientific memory entry.

Never conclude that a data recipe is bad from a failed or incomplete run.

## Supersede and refute

Do not edit an old JSONL line. Append a new entry with `--supersedes` when new
evidence replaces an earlier belief. Use status `refuted` when evidence directly
invalidates the current statement. Preserve both entries and their evidence.

```bash
python "${MEMORY}" \
  --campaign-root "${CAMPAIGN_ROOT}" \
  --iteration iter_003 \
  --type conclusion \
  --status supported \
  --confidence high \
  --statement "The earlier gain did not reproduce under the clean protocol" \
  --evidence experiments/campaign_name/iter_003/results/analysis.json \
  --supersedes mem-previous-id
```

## Render current memory

Regenerate the machine-readable and human-readable experiment tree, then the
current knowledge index:

```bash
python .agents/skills/experiment-memory/scripts/render_experiment_tree.py \
  --campaign-root "${CAMPAIGN_ROOT}"

python .agents/skills/experiment-memory/scripts/render_memory.py \
  --campaign-root "${CAMPAIGN_ROOT}"
```

The tree renderer writes `memory/experiment_tree.json` and
`memory/experiment_tree.md`. It flags structural design gaps including missing
parent comparisons, multi-variable attribution risk without an orthogonal
control, unreplicated improvements, missing analysis, relation misuse, weak
parents, and unclassified failures. Treat warnings as planning signals, not
automatic scientific conclusions.

The memory index contains current, non-superseded entries grouped by type.
Use `--include-history` when auditing refuted and superseded knowledge. Do not
hand-edit rendered files as sources of truth.

## End-of-iteration memory gate (`experiment_memory_update`)

Before starting the next scientific iteration:

1. Confirm logging and result artifacts are complete. `experiment_memory_update`
   runs before `experiment_plan` in the pipeline, so analysis of a baseline or
   a proposed next experiment is not evidence that the proposed experiment has
   run.
2. Do not create or finalize the current iteration's scientific node as
   `completed` from analysis, planning, or memory artifacts alone. A node may
   transition to `completed` only after this iteration has a terminal,
   protocol-valid training/evaluation result and direct-parent comparison. If
   those artifacts do not exist yet, leave node registration to
   `experiment_plan`, which must create it as `planned`; record the analysis as
   an observation or hypothesis instead.
3. Record the iteration's stable observations and valid outcome against that
   experiment ID.
4. Update hypothesis status and attribution limits.
5. Record negative results and eliminated options.
6. Supersede conflicting memories.
7. Regenerate the tree and index, then review every design warning before
   selecting the next parent and intervention.

If no reliable knowledge was produced, record that fact as an observation with
the blocking evidence rather than inventing a conclusion.

## Handoff

Return both ledgers, the rendered tree/index paths, experiment and memory IDs
added or updated, unresolved design warnings, and low-confidence questions. A
resumed agent should reconstruct both the campaign's beliefs and the exact
parent-child path that produced them.

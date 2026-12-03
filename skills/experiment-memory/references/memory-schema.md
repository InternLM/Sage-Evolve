# Memory Schema

The memory system has two append-only ledgers:

- `memory/experiments.jsonl`: versioned experiment nodes and parent edges.
- `memory/memory.jsonl`: evidence-backed knowledge linked to experiment IDs.

Rendered `experiment_tree.json`, `experiment_tree.md`, and `index.md` are
derived views, not sources of truth.

## Experiment lineage schema

Every event in `experiments.jsonl` contains:

| Field | Meaning |
|---|---|
| `event_id` | Unique append event identity |
| `experiment_id` | Stable experiment/node identity |
| `parent_experiment_id` | Exactly one parent, null only for the root |
| `relation` | `root`, `child`, `control`, `replication`, or `retry` |
| `version` | Monotonic snapshot version for this experiment |
| `status` | `planned`, `running`, `completed`, `failed`, or `invalid` |
| `result` | Baseline, pending, scientific outcome, or operational failure |
| `hypothesis` | Frozen testable hypothesis for the edge |
| `change_summary` | Frozen description of the parent-to-child intervention |
| `changed_variables` | Explicit scientific variables changed from the parent |
| `failure_class` | Scientific, evidence, infrastructure, evaluation, or scheduling failure |
| `metrics` | Named metrics for this node |
| `evidence` | General node evidence |
| `parent_comparison_evidence` | Aligned direct-parent comparison artifacts |
| `analysis_evidence` | Result and error analysis artifacts |

The latest event for an `experiment_id` is its current state. Parent,
relation, hypothesis, change summary, and changed variables are immutable.
Status, result, metrics, and evidence evolve through appended versions.

There must be exactly one root. New non-root nodes must name an existing
parent. Retries and replications cannot change scientific variables.

## Knowledge memory schema

`memory/memory.jsonl` contains one JSON object per line.

## Required fields

| Field | Meaning |
|---|---|
| `schema_version` | Memory schema version |
| `memory_id` | Stable unique identity |
| `created_at` | UTC ISO-8601 timestamp |
| `campaign_id` | Campaign-root directory name |
| `iteration` | Iteration that produced the entry |
| `experiment_id` | Existing experiment-tree node that produced the entry |
| `type` | Knowledge category |
| `statement` | Compact, falsifiable knowledge statement |
| `status` | Lifecycle state |
| `confidence` | Evidence confidence |
| `scope` | Model, benchmark, protocol, data, or environment scope |
| `evidence` | One or more evidence references |

Optional fields are `metrics`, `tags`, `related_memory`, and `supersedes`.

## Lifecycle states

```text
active, testing, supported, refuted, superseded, open
```

- Use `testing` for a hypothesis under active experiment.
- Use `supported` for evidence-backed observations and conclusions.
- Use `active` for current constraints, decisions, and lessons.
- Use `open` for unresolved questions.
- Use `refuted` only when evidence directly contradicts the statement.
- A later entry's `supersedes` list makes the referenced entry effectively
  superseded without editing old JSONL.

## Scope

Scope prevents accidental transfer. Include applicable fields:

```json
{
  "base_model": "...",
  "model_family": "...",
  "benchmark": "...",
  "eval_protocol": "...",
  "data_recipe": "...",
  "training_recipe": "...",
  "infrastructure": "..."
}
```

Omit unknown fields instead of guessing. A memory with an empty or mismatched
scope requires review before reuse.

## Evidence

Evidence references should resolve to immutable or versioned artifacts when
possible. Examples:

```text
instruction.md#objective
iter_002/configs/train.py
iter_002/results/train_status.json
iter_002/results/eval_record.json
iter_002/analysis/error_analysis.md
logs/events.jsonl#evt-...
```

Do not cite chat prose as the only evidence when a primary artifact exists.

## Metrics

Store metric names, values, units, protocol identifiers, and comparator where
needed. Do not mix partial and complete evaluation metrics. Mark preliminary
values explicitly in scope or statement and never promote them to conclusions
without complete evidence.

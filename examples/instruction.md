# Example Experiment Instruction

Draft your experiment goal in plain text before filling in `experiments/campaign.json`.

## 1. Objective

Improve the base model's performance on target benchmark `<benchmark_name>` (for example, long-context multi-document reasoning) without regressing general instruction-following metrics.

- Base model: `/absolute/path/to/base-model`
- Baseline checkpoint: `/absolute/path/to/baseline-checkpoint`
- Baseline eval record: `/absolute/path/to/baseline-eval-record.json`

## 2. Data Policy

- Keep the existing base training mix immutable; add at most `N` verified public incremental rows per iteration.
- Only use public datasets with training-compatible licenses; record source URL, revision, license, and SHA-256 for every downloaded file.
- Keep all protected evaluation / test splits strictly out of training data.
- Validate all final JSONL shards with `sft-data-validator` (plus any custom rules) before training; block submission on any invalid row.

## 3. Training Controls

- Always train from `inputs.base_model` (never resume from a previous incremental checkpoint unless explicitly testing continued training).
- Freeze non-data settings across comparable iterations:
  - Framework: `xtuner` (or `verl` / `slime` / `miles` / `areal`)
  - Epochs: `1`
  - Sequence length: `32768`
  - Global batch size: `128`
  - Seed: `42`
- Change only one scientific variable per iteration (e.g. data source selection or mixture ratio).

## 4. Evaluation & Acceptance Gate

- Evaluate every finished HF checkpoint under the same frozen evaluation protocol as the baseline (`oss-eval-runner`).
- Require zero missing or duplicate prediction items before scoring.
- Compare item-level gains and regressions against both the baseline and the direct parent experiment, then record the outcome in campaign memory before planning the next iteration.

# Unified Manifest Schema

## Purpose

Use one envelope for all data-pipeline artifacts so the harness can consume
discovery, download, direct SFT materialization, profiling, and contamination
outputs
without per-script adapters.

## Envelope

Every manifest is JSON and must include:

```json
{
  "manifest_version": "1.0",
  "artifact_type": "download",
  "created_at": "2026-07-30T00:00:00+00:00",
  "created_by": {
    "script": "scripts/hf_download_dataset.py",
    "script_version": "1.0"
  },
  "run": {
    "id": "optional-run-id",
    "cwd": "/absolute/workdir"
  },
  "source": {
    "platform": "huggingface",
    "id": "openai/gsm8k",
    "url": "https://huggingface.co/datasets/openai/gsm8k",
    "revision": "740312add88f781978c0658806c59bc2815b9866",
    "license": "mit"
  },
  "inputs": [],
  "outputs": [],
  "metrics": {},
  "policy": {},
  "risks": [],
  "notes": []
}
```

## Artifact Types

Use these values:

| Type | Meaning |
|---|---|
| `discovery` | Query plan and ranked candidate datasets. |
| `download` | Raw file download or snapshot acquisition. |
| `normalization` | Raw labeled data directly materialized in a declared SFT schema. |
| `profile` | Schema/count/length/quality profile. |
| `contamination` | Protected split overlap or leakage report. |
| `credential_test` | Read-only credential and small-download validation. |

## File Entries

Each `inputs[]` and `outputs[]` item should use:

```json
{
  "path": "relative/or/absolute/path",
  "role": "raw_parquet",
  "size_bytes": 2306545,
  "sha256": "..."
}
```

If a file does not exist locally, use `url` and omit file hash:

```json
{
  "url": "https://...",
  "role": "evidence_url"
}
```

## Source

Recommended fields:

```json
{
  "platform": "huggingface|github|kaggle|openml|zenodo|figshare|local|mixed",
  "id": "platform-specific dataset/repo/record id",
  "url": "human-readable URL",
  "revision": "commit/release/version/doi",
  "published_at": "optional source publication timestamp",
  "data_updated_at": "optional actual data/content update timestamp",
  "repository_updated_at": "optional maintenance timestamp",
  "config": "optional config",
  "split": "optional split",
  "license": "optional license"
}
```

## Metrics

Use script-specific metrics but prefer stable names:

```json
{
  "candidate_count": 128,
  "row_count": 90447,
  "empty_input_rows": 0,
  "exact_match_count": 0,
  "ngram_match_count": 0,
  "total_size_bytes": 331786656
}
```

## Policy

Use for training permissions and constraints:

```json
{
  "train_allowed": "true|false|review",
  "protected_splits": ["test", "validation"],
  "license_checked": false,
  "contamination_checked": true
}
```

## Risks

Risks are machine-readable objects:

```json
{
  "level": "low|medium|high",
  "type": "license_unknown|benchmark_contamination|network_flaky|format_nested",
  "message": "Human-readable explanation"
}
```

## Compatibility

Older script-specific fields may remain under `details`. New harness code
should read the unified envelope first and treat `details` as optional
platform-specific metadata.

## Validation

Use:

```bash
python .agents/skills/new-data-public-ingestion/scripts/validate_manifest.py \
  path/to/download_manifest.json \
  path/to/dataset.v001.sft.jsonl.manifest.json
```

The current helper validates required envelope keys, manifest version, and
basic field types. It does not validate every artifact-specific metric.

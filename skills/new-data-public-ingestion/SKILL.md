---
name: new-data-public-ingestion
description: Discover, download, assess, and convert public training data for benchmark-driven or capability-driven SFT improvement. Use when Codex needs to turn a target benchmark or capability gap into candidate datasets, search Hugging Face/Kaggle/GitHub/Zenodo/Figshare/OpenML, validate credentials, download immutable source files, directly materialize labeled data in the target SFT schema, filter low-quality responses, invoke sft-data-validator, and record contamination, license, provenance, and quality risks.
---

# New Data Public Ingestion

Build an auditable data acquisition path:

```text
target -> discover -> score -> preview -> download -> materialize SFT
-> assess response quality -> hand off upgrades when needed -> validate
```

Use this skill before an SFT data optimization loop needs new external data.
Benchmark artifacts may be downloaded for inspection and reproducibility.
Keep benchmark evaluation/test items out of training data unless the user
explicitly authorizes a contamination experiment.

## Resource Map

Read only the references needed for the current task:

- For target analysis, query expansion, candidate scoring, and source ranking,
  read [references/discover.md](references/discover.md).
- For credentials, token files, verified platforms, and API-specific download
  patterns, read [references/download.md](references/download.md) and
  [references/credentials.md](references/credentials.md).
- For required manifest fields and artifact envelopes, read
  [references/manifest-schema.md](references/manifest-schema.md).
- For schema inference, direct SFT conversion, and contamination checks, read
  [references/normalization.md](references/normalization.md).
- Before declaring any materialized training file ready for SFT, invoke
  `$sft-data-validator` for the target training schema and treat its verdict as
  a blocking format gate.
- When downloaded records contain assistant responses, assess whether those
  responses are suitable for SFT and filter or quarantine low-quality rows with
  explicit reason codes and evidence before validation.
- For issues observed in real tests from this workspace, read
  [references/known-issues.md](references/known-issues.md).

Scripts:

- `scripts/target_spec.py`: write standalone `target_spec.json` when policy
  must be captured before discovery or reused across runs.
- `scripts/preview_hf_dataset.py`: inspect Hugging Face dataset metadata,
  configs/splits, estimated size, and sample rows before download.
- `scripts/hf_download_dataset.py`: download Hugging Face dataset files with
  `snapshot_download`, commit revision, SHA-256, and manifest output.
- `scripts/download_public_dataset.py`: download selected public files from
  GitHub, Kaggle, OpenML, Zenodo, and Figshare with a unified
  `download_manifest.json`.
- `scripts/sft_conversion.py`: shared helpers for direct text-dialog SFT
  materialization and atomic, non-overwriting JSONL writes.
- `scripts/parquet_to_jsonl.py`: convert supported labeled parquet datasets
  directly to `chat_messages` SFT JSONL.
- `scripts/extract_archive.py`: safely extract zip/tar archives with optional
  member filters and an extraction manifest.
- `scripts/tabular_to_jsonl.py`: convert labeled CSV/TSV/XLSX/JSON/JSONL/ARFF
  tables directly to text-dialog SFT using explicit target/prompt/reasoning
  column mappings.
- `scripts/quality_report_jsonl.py`: profile candidate SFT JSONL for required
  fields, empty text, length stats, duplicate full rows, and source counts.
- `scripts/contamination_check.py`: compare protected benchmark JSONL against
  candidate JSONL with normalized exact-match and optional n-gram overlap.
- `scripts/discover_datasets.py`: minimal multi-source discovery for a target
  benchmark/capability using Hugging Face, GitHub, Zenodo, Figshare, OpenML,
  and Kaggle.
- `scripts/manifest_utils.py`: shared helpers for manifest envelopes, file
  hashes, and validation.
- `scripts/validate_manifest.py`: validate one or more unified manifest JSON
  files.
- `scripts/test_data_tokens_download.py`: perform small read-only download
  tests for Hugging Face, GitHub, Zenodo, Figshare, OpenML, and Kaggle
  credentials.

Install runtime dependencies from `requirements-data-pipeline.txt`.

## Inputs To Resolve

Require or infer:

- Target type: benchmark name, capability description, task family, language,
  domain, or observed failure slice.
- Training policy: whether benchmark train data is allowed, whether dev/test
  data is protected, license constraints, maximum download size, and whether
  gated/private datasets may be used.
- Output layout: campaign/work directory, immutable raw download directory,
  manifest directory, versioned SFT candidate path, validation directory, and
  quality report path.
- Available credentials: source local env files first; never print tokens.
- Response-quality policy: evidence that makes an existing response acceptable,
  rejectable, or a target for trajectory upgrading.

If the user only provides a capability, create a query plan before searching.
If the user provides a benchmark, check or create a benchmark registry entry
before free-form search.
When policy is not specified, default to `benchmark_train=review`,
`protected_splits=["test","validation","dev"]`, gated/private disabled, and
unknown licenses requiring review.

## Discover

1. Convert the target into a query plan:
   - Canonical benchmark names and aliases.
   - Task family and subskills.
   - Dataset families and known related benchmarks.
   - Exclusion terms for protected eval/test data.
2. Search multiple sources when available:
   - Hugging Face datasets for LLM/NLP datasets.
   - GitHub for original benchmark repos, scripts, and data mirrors.
   - Kaggle/OpenML for tabular and competition data.
   - Zenodo/Figshare/Dataverse for paper-attached data.
   - arXiv/Semantic Scholar/Papers with Code for source discovery, not as
     primary data stores.
3. Score candidates by relevance, provenance, license, downloadability,
   split/config availability, format cost, contamination risk, and recency.
   Among otherwise comparable candidates, prefer newer data releases or
   content revisions. Treat repository maintenance dates as weaker evidence
   than publication or actual data-update dates.
4. Produce `candidates.json` and `ranked_candidates.json` before full
   downloads.
5. Preview representative records and produce `candidate_selection_review.json`
   before full downloads. Compare candidates against the target's actual task
   contract, required capabilities, observed failure slices, and current data
   coverage; record the evidence for every select/reject decision.
6. Treat discovery scores as triage, not permission to download or train; review
   `reject_reasons`, `review_reasons`, license, and policy before downloading.

Do not trust simple search recall. Exact benchmark names often fail to return
the canonical dataset in a generic search API; use registry seeds and multiple
query variants.

Do not reject a candidate merely because its tasks are highly similar to the
target benchmark. Independent examples that exercise the same capability,
task pattern, domain, or difficulty are desirable training candidates. Treat a
record as benchmark contamination only when it is the protected original item
or the same underlying item carried through a copy, mirror, reformat,
translation, or answer-preserving transformation. Similarity scores are review
signals, not proof of contamination.

The benchmark dataset itself is a valid download candidate. Separate permission
to download from permission to train: download public benchmark artifacts when
needed for inspection, profiling, provenance, or an allowed training split,
while keeping protected evaluation items excluded from training by default.
Do not silently include weak or low-quality assistant responses; record quality
findings in the selection review and filter out unsuitable rows before
materialization.

## Download

Before full download, generate or collect:

```text
source URL / repo_id
revision or release id
publication date / actual data-update date / repository maintenance date
license
gated/private status
configs and splits
file list
estimated bytes
sample rows
train_allowed policy
```

Then download with:

- Immutable revision when possible: commit hash, release id, DOI, or file ETag.
- Allow/include patterns instead of entire repository snapshots by default.
- Retry and timeout handling.
- SHA-256 for every downloaded file.
- `download_manifest.json` in the destination directory.

Use `scripts/hf_download_dataset.py` for Hugging Face. Use
`scripts/download_public_dataset.py` for GitHub, Kaggle, OpenML, Zenodo, and
Figshare. Read [references/download.md](references/download.md) for exact
commands and platform-specific identifiers. Use manual download logic only for
platforms that neither script supports, and preserve equivalent revision,
checksum, provenance, and manifest information.

Do not assume newer automatically means better. Relevance, label quality,
training permission, provenance, and contamination safety remain blocking or
higher-priority considerations. Record the date field, its meaning, and the
fixed `recency_as_of` date used for ranking.

For Hugging Face, prefer:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
python .agents/skills/new-data-public-ingestion/scripts/hf_download_dataset.py \
  --repo-id openai/gsm8k \
  --patterns 'main/train-00000-of-00001.parquet' README.md \
  --local-dir downloads/openai__gsm8k
```

## Materialize Standard SFT

Do not create or deliver a generic `instruction`/`input`/`output` intermediate
JSONL. Keep raw downloads immutable and convert labeled records directly into
the exact training schema. For ordinary text data, default to the
`sft-data-validator` `chat_messages` schema:

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {
      "role": "assistant",
      "reasoning_content": "...",
      "content": "..."
    }
  ],
  "source": ["dataset/name"],
  "metadata": {
    "row_id": "...",
    "revision": "...",
    "split": "...",
    "content_sha256": "..."
  }
}
```

Omit `reasoning_content` for no-think records. Populate it only from an
explicit reasoning field or a deterministic, documented split such as GSM8K's
`####` delimiter. Never fabricate reasoning or use an empty string to mark a
no-think record.

Convert only records with a reliable user prompt and nonempty gold assistant
response. Keep unlabeled plain text as raw source until a separate labeling or
rollout workflow produces a response; do not turn it into an SFT record with an
empty answer. Require a dataset-specific template when fields are ambiguous.

During direct materialization, run:

- Schema detection and required field checks.
- Direct conversion to the declared `sft-data-validator` schema format (`data_format_type`).
- Provenance preservation for source, split, row id, and content hash.
- Exact and near-duplicate checks.
- Benchmark contamination checks against protected splits.
- License and training-use policy checks.
- Small sample human-readable preview.

Preserve source identity, row mapping, hashes, field mappings, skipped/error
counts, and conversion parameters in the output metadata and manifest. Do not
silently skip an ambiguous or invalid row; fail the conversion, fix the mapping
or source version, and rerun into a new output path.

After materialization:

1. Invoke `$sft-data-validator` on every complete candidate JSONL or shard with
   the exact declared `data_format_type`.
2. Block SFT submission unless the validator reports zero rejected/removed
   rows and reconciled input/output counts according to that skill's contract.

The local quality and contamination scripts complement this gate; they do not
replace `$sft-data-validator`, which checks the final SFT schema and loss mask.

## Assess Response Quality And Hand Off Upgrades

After direct SFT materialization, inspect existing assistant responses before
declaring the data training-ready. Treat format validity and response quality
as separate gates: a schema-valid response may still be unsuitable for SFT.

Flag a record for trajectory upgrading when evidence shows one or more of:

- Missing, incomplete, or invalid reasoning for a task that requires reasoning.
- Incorrect, contradictory, repetitive, templated, or otherwise low-quality
  reasoning or final response.
- A final response that violates the source task's answer contract.
- A mismatch against a reliable gold answer or deterministic verifier.
- Reliable provenance showing that the existing response was generated by an
  older, weaker, or low-quality rollout process and the response itself merits
  replacement.

Do not infer poor quality from model age alone when the response is already
reliable. Record concrete evidence and a stable reason code for every selected
record. If answer quality cannot be determined automatically, mark the record
for review rather than silently accepting or rejecting it.

Write filtered/flagged low-quality records to an immutable review log with
concrete reason codes and evidence, preserve the downloaded source unchanged,
and run `$sft-data-validator` on the accepted SFT artifact before training.

## Dispose Of Detected Contamination

When a contamination check flags candidate rows against a protected split, the
default disposition is to **remove the confirmed rows and continue with the
clean remainder**, not to discard the dataset or switch sources. Reject the
whole dataset or block only in the narrow cases named below.

1. Separate genuine contamination from coincidental overlap. A similarity or
   shingle/n-gram hit is a review signal, not proof (see the contamination
   definition above). Inspect the actual overlapping span. Digit runs, alphabet
   or enumeration sequences, table/list boilerplate, generic instructions, and
   common phrasing are **not** contamination. Treat a candidate row as
   contaminated only when it is the protected original item, or the same
   underlying item carried through a copy, mirror, reformat, translation, or
   answer-preserving transformation — including a protected item that embeds the
   candidate question verbatim inside its context.
2. For each confirmed contaminated row, remove that specific row from the unique
   candidate set. Keep the raw download immutable; filter only the downstream
   unique/SFT artifact. Append one record per removed row to
   `contamination_removed_rows.jsonl` with the candidate row id, the matched
   protected item id, the overlapping span, and the match type.
3. Re-run the contamination check on the filtered set to confirm zero remaining
   confirmed hits, and reconcile counts: `input − removed = output`.
4. Stop as `blocked` (with a non-`none` `failure_class`) only when: the entire
   candidate dataset is derived from the protected set (a copy, mirror, or
   translation of the benchmark itself); or removals drop the increment below
   the plan's required useful volume; or a match cannot be classified as
   genuine-versus-coincidental from available evidence. Name the reason and the
   exact counts.
5. Encode the outcome in the structured stage contract, never in prose. If
   contamination changes the stage outcome, still return the required structured
   result — `status=succeeded` with the removed counts in `metrics` and the
   removed-rows manifest plus contamination report in `artifacts` when the clean
   remainder is sufficient, or `status=blocked` with a `failure_class` when a
   case in step 4 holds. Do not end the turn with a narrative message in place
   of the required structured output; a finding recorded only as free text is
   lost and the attempt is failed as a contract violation.

## Required Artifacts

For every data acquisition task, preserve:

- `target_spec.json`: normalized target and policy constraints.
- `query_plan.json`: generated query families and source choices.
- `candidates.json`: raw candidates with evidence URLs.
- `ranked_candidates.json`: candidate scores and reject reasons.
- `candidate_selection_review.json`: sample-backed selection decisions,
  target-gap coverage, contamination disposition, upgradeability, and the exact
  datasets/configs/splits chosen for download.
- `discovery_manifest.json`: unified discovery manifest.
- `preview.jsonl`: small row previews before full download.
- `download_manifest.json`: exact files, versions, sizes, hashes.
- `<dataset>.<version>.sft.jsonl`: final candidate in the declared training
  schema, never an intermediate interchange schema.
- `<candidate>.manifest.json`: raw-to-SFT mapping, hashes, exact template,
  `data_format_type`, counts, policy, and provenance.
- `quality_report.md`: schema, counts, filters, risks, and open questions.
- `response_quality_report.md`: response-quality findings, counts by reason,
  evidence limits, and the upgrade/no-upgrade decision.
- `contamination_removed_rows.jsonl`: one record per row removed by contamination
  disposition, with candidate row id, matched protected item id, overlapping
  span, and match type. Preserve even when empty to record the zero-removal
  decision alongside the contamination report.
- Validation evidence required by `$sft-data-validator`, stored outside the raw
  and candidate files.

At minimum, run the quality and response-quality reviews after SFT
materialization, run contamination checks whenever a protected benchmark or
held-out split is in scope, filter out unsuitable low-quality responses, and
run `$sft-data-validator` on the final artifact before any training meta or
submission is created.

Keep raw downloads read-only after acquisition. Never overwrite manifests from
previous runs; create a new run directory or versioned manifest.

## Safety Rules

- Do not print or commit tokens or local caches. Read
  [references/credentials.md](references/credentials.md), use
  `scripts/load_data_tokens.sh`, and prefer
  `DATA_TOKENS_ENV=/path/to/local_tokens.env` for external secret storage.
- Do not train on benchmark dev/test/eval data by default.
- Do not infer that a split exists; inspect configs/splits first.
- Do not silently use `main` as a reproducibility identity; resolve it to a
  commit hash or release id.
- Do not download huge repos without a size budget and include/allow patterns.
- Do not conflate public availability with training permission; record license
  and usage constraints.

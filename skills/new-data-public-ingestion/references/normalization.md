# Direct SFT Conversion Reference

## Goal

Keep raw downloads immutable and convert labeled source rows directly into the
target SFT schema expected by `$sft-data-validator`. Do not materialize a generic
`instruction`/`input`/`output` interchange file.

## Select The Target Schema

Use the `messages` JSONL schema required by your trainer, and validate every
output with `$sft-data-validator` (which performs minimal JSON / `messages`
structure checks out of the box and accepts user-defined `--custom-validator`
rules for stricter trainer/modality policies):

| Data | Default `data_format_type` label |
| --- | --- |
| Text dialog (with optional `reasoning_content` / `tool_calls`) | `chat_messages` |
| Image / video / audio multimodal dialog | `multimodal_messages` *(add custom rules as needed)* |

The bundled converters currently implement text dialogs only. Build a
dataset-specific adapter for image/video or a different schema; do not force
those records through the text converter.

Minimal text no-think record:

```json
{
  "messages": [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"}
  ],
  "source": ["dataset/name"],
  "metadata": {
    "row_id": "0",
    "revision": "immutable-revision",
    "split": "train",
    "content_sha256": "..."
  }
}
```

For a verified reasoning trace, add `reasoning_content` to the assistant while
keeping the final response in `content`. Omit `reasoning_content` for no-think
data. An empty string is not a no-think marker in V0.3.

## Promotion Rules

Convert a record only when all of the following are known:

- The user prompt or deterministic prompt construction.
- A nonempty gold or accepted assistant response.
- The exact target `data_format_type`.
- Source dataset, immutable revision, split, row identity, license, and
  `train_allowed` policy.
- A deterministic field mapping that does not guess where reasoning ends and
  the final answer begins.

Keep unlabeled documents, empty-answer rows, ambiguous schemas, and unsupported
modalities as raw source. Send them to a separate labeling/rollout workflow;
do not create structurally valid but semantically empty SFT examples.

Write a new versioned output path. Fail rather than overwrite an existing SFT
candidate or manifest. Do not silently drop a failed row: repair the mapping or
source version and rerun the complete conversion.

## Bundled Converters

### Parquet templates

`parquet_to_jsonl.py` directly emits `chat_messages` JSONL. It requires
an explicit implemented template; there is no generic `raw` output mode.

```bash
python .agents/skills/new-data-public-ingestion/scripts/parquet_to_jsonl.py \
  --input downloads/openai__gsm8k/main/train-00000-of-00001.parquet \
  --output datas/gsm8k_train.v001.sft.jsonl \
  --template gsm8k \
  --source openai/gsm8k \
  --revision 740312add88f781978c0658806c59bc2815b9866 \
  --config main \
  --split train \
  --license mit \
  --train-allowed review
```

Implemented templates:

- `gsm8k`: use `question` as the prompt; split the last `####` in `answer`
  into `reasoning_content` and final `content`. If the delimiter is absent,
  preserve the whole answer as no-think `content` rather than guessing.
- `hotpotqa`: flatten the structured context into the user prompt and use the
  gold answer as no-think assistant `content`.

The output manifest records `data_format_type`, exact template, row count,
source revision, hashes, and training-use policy.

### Labeled tabular files

`tabular_to_jsonl.py` supports CSV/TSV/XLSX/JSON/JSONL/ARFF and directly emits
`chat_messages` JSONL. A target column is mandatory.

```bash
python .agents/skills/new-data-public-ingestion/scripts/tabular_to_jsonl.py \
  --input downloads/example/train.csv \
  --output datas/example_train.v001.sft.jsonl \
  --source example/train \
  --prompt-column question \
  --reasoning-column rationale \
  --target-column answer \
  --instruction 'Answer the question.' \
  --train-allowed review
```

- `--target-column` supplies assistant `content` and is required.
- `--reasoning-column` is optional and supplies `reasoning_content` only when
  nonempty.
- `--prompt-column` is optional. Remaining non-target/non-reasoning columns are
  serialized as prompt context.
- Without a prompt column, the instruction plus remaining feature columns form
  the user prompt.

Do not use a label column merely because it exists. Verify that predicting it
is the intended capability and that its values are valid assistant responses.

### Plain text and unsupported datasets

There is intentionally no plain-text-to-SFT converter. A document alone has no
gold assistant response. Preserve the downloaded text, generate or annotate a
response through the owning data workflow, then write a dataset-specific direct
adapter for the resulting prompt/response fields.

For a new adapter:

1. Declare one exact `data_format_type`.
2. Require explicit source fields and reject missing/ambiguous values.
3. Preserve raw row identity and content hash in metadata.
4. Separate reasoning only from an explicit field or deterministic documented
   delimiter; otherwise emit no-think content.
5. Write atomically to a new path and record the mapping in a manifest.
6. Run the complete output through `$sft-data-validator`.

Use `scripts/sft_conversion.py` for the shared text record builder and atomic
JSONL writer.

## Quality And Contamination Checks

Profile the final SFT candidate:

```bash
python .agents/skills/new-data-public-ingestion/scripts/quality_report_jsonl.py \
  --input datas/gsm8k_train.v001.sft.jsonl \
  --report-md results/gsm8k_train.v001.quality.md
```

Check protected benchmark overlap using the most precise available source or
message fields. For direct dialog JSONL, `messages` can be used for broad
n-gram screening; prefer a dataset-specific prompt field preserved in metadata
for aligned exact matching.

```bash
python .agents/skills/new-data-public-ingestion/scripts/contamination_check.py \
  --protected protected/benchmark.jsonl \
  --candidate datas/gsm8k_train.v001.sft.jsonl \
  --protected-fields question \
  --candidate-fields metadata.raw_fields.question \
  --output-json results/contamination.json \
  --output-md results/contamination.md
```

These checks cover provenance, quality, duplication, and contamination. They
do not prove SFT schema compatibility.

## Blocking Validation Gate

Invoke `$sft-data-validator` with the declared `data_format_type` on the full
candidate and every shard. Sampling is diagnostic only. Block training when
any record is rejected, removed, skipped, or unaccounted for, or when row
counts do not reconcile. Store validator logs, passed/rejected artifacts,
statistics, exact command, `validation_record.json`, and final verdict outside the
raw and candidate files.

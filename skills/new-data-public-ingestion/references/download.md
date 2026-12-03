# Download Reference

## Credential Loading

In this workspace, load local credentials with:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
```

This sources `DATA_TOKENS_ENV` when set, otherwise the skill-local fallback
`secrets/local_tokens.env`. Do not print token values.

## Hugging Face

Use `scripts/hf_download_dataset.py` for reproducible downloads:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
python .agents/skills/new-data-public-ingestion/scripts/hf_download_dataset.py \
  --repo-id hotpotqa/hotpot_qa \
  --patterns 'distractor/train-*.parquet' README.md \
  --local-dir downloads/hotpotqa__hotpot_qa
```

The script records:

- `repo_id`
- requested and resolved revision
- allow patterns
- local directory
- HF cache settings
- file paths, sizes, SHA-256 hashes

It writes a unified `download_manifest.json` following
[manifest-schema.md](manifest-schema.md), with older HF-specific fields under
`details`.

Prefer allow patterns. Avoid full repo snapshots unless the size is known and
approved.

Before downloading, preview configs/splits and sample rows:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
python .agents/skills/new-data-public-ingestion/scripts/preview_hf_dataset.py \
  --repo-id openai/gsm8k \
  --config main \
  --split train \
  --output-jsonl previews/openai__gsm8k_train.preview.jsonl
```

## GitHub

Use `scripts/download_public_dataset.py` when a GitHub candidate is selected.
Record the commit SHA or release tag when available.

The unified downloader defaults to a 10 GiB total output budget. Set a tighter
budget for each run with `--max-download-bytes`; the downloader streams HTTP
responses and deletes an incomplete destination file if the budget is crossed.
Kaggle downloads first enter the `kagglehub` cache, so the limit applies before
copying cached files into the destination, not before Kaggle network transfer.

Use `GITHUB_TOKEN` for API calls:

```python
headers = {
    "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
    "Accept": "application/vnd.github+json",
}
```

Discovery pattern:

1. Search repositories or code.
2. Read README, releases, and data directory listing through API.
3. Download small raw files through `download_url` or release assets.
4. Record commit SHA or release tag.

Avoid relying on a moving branch raw URL without recording commit SHA.

Example:

```bash
python .agents/skills/new-data-public-ingestion/scripts/download_public_dataset.py \
  --source github \
  --repo openai/openai-cookbook \
  --path README.md \
  --local-dir multi_source_download_trials/github_openai_cookbook
```

## Zenodo

Use `scripts/download_public_dataset.py` when a Zenodo candidate is selected.
Record DOI/record id plus checksums.

Use `ZENODO_TOKEN` through `access_token` query parameter or API-supported auth.
For public data, token is usually not needed, but keeping it loaded makes rate
and permission behavior consistent.

Tested read-only flow:

1. `GET https://zenodo.org/api/deposit/depositions` for token validity.
2. `GET https://zenodo.org/api/records?q=...`
3. Download a small file from a record file link.

Record DOI or record id and file checksum when available.

Example:

```bash
python .agents/skills/new-data-public-ingestion/scripts/download_public_dataset.py \
  --source zenodo \
  --id 10310736 \
  --path is477-fall2023-final-project-v1.zip \
  --local-dir multi_source_download_trials/zenodo_10310736
```

## Figshare

Use `scripts/download_public_dataset.py` when a Figshare candidate is selected.
Record article/file ids.

Use:

```python
headers = {"Authorization": f"token {os.environ['FIGSHARE_TOKEN']}"}
```

Tested read-only flow:

1. `GET https://api.figshare.com/v2/account`
2. `POST https://api.figshare.com/v2/articles/search`
3. `GET /v2/articles/{article_id}/files`
4. Download `download_url`.

Record article id, version, file id/name, and SHA-256.

Example:

```bash
python .agents/skills/new-data-public-ingestion/scripts/download_public_dataset.py \
  --source figshare \
  --id 33120047 \
  --path 'Final data after difference.xlsx' \
  --local-dir multi_source_download_trials/figshare_33120047
```

## OpenML

Use `scripts/download_public_dataset.py` for selected OpenML candidates and
record the dataset id/version.

Credentials:

```text
OPENML_API_KEY in `secrets/local_tokens.env`
```

REST tested flow:

1. `GET https://www.openml.org/api/v1/json/data/61`
2. Download the dataset URL from `data_set_description.url`.

The official Python package can also read environment-driven configuration when
wrapped by the skill loader; prefer the skill-local env file for migration.

Example:

```bash
python .agents/skills/new-data-public-ingestion/scripts/download_public_dataset.py \
  --source openml \
  --id 61 \
  --local-dir multi_source_download_trials/openml_iris
```

## Kaggle

Use `scripts/download_public_dataset.py` for selected public dataset handles.

Credentials:

```text
KAGGLE_API_TOKEN in `secrets/local_tokens.env`
KAGGLEHUB_CACHE under the skill directory
```

Use `kagglehub` for token-based public dataset downloads:

```python
import kagglehub
path = kagglehub.dataset_download("uciml/iris", path="Iris.csv")
```

The legacy `kaggle` CLI installed on Python 3.10 expects `kaggle.json` and does
not accept the new `KGAT_...` token by itself. Prefer `kagglehub` unless the
user provides legacy `KAGGLE_USERNAME` and `KAGGLE_KEY`.

Discovery support is currently seed-first for Kaggle because `kagglehub` has a
stable download API but no broad search API in the installed version. The
legacy search path is attempted best-effort and records an unavailable warning
when `kaggle.json` is missing.

Example:

```bash
python .agents/skills/new-data-public-ingestion/scripts/download_public_dataset.py \
  --source kaggle \
  --id uciml/iris \
  --path Iris.csv \
  --local-dir multi_source_download_trials/kaggle_iris
```

## Multi-Source Download Tests

The downloader was tested successfully on:

| Source | Test id/path | Output |
|---|---|---|
| GitHub | `openai/openai-cookbook`, `README.md` | `multi_source_download_trials/github_openai_cookbook/download_manifest.json` |
| Kaggle | `uciml/iris`, `Iris.csv` | `multi_source_download_trials/kaggle_iris/download_manifest.json` |
| OpenML | dataset `61` | `multi_source_download_trials/openml_iris/download_manifest.json` |
| Zenodo | record `10310736` | `multi_source_download_trials/zenodo_10310736/download_manifest.json` |
| Figshare | article `33120047` | `multi_source_download_trials/figshare_33120047/download_manifest.json` |

All five manifests validate with `scripts/validate_manifest.py`, and token leak
checks over the trial directory are clean.

## Post-Download Processing

After non-HF downloads, extract archives when needed. Convert only labeled
records with a reliable prompt and assistant response directly to the target
SFT schema; keep unlabeled files in the immutable raw download directory.

Archive extraction:

```bash
python .agents/skills/new-data-public-ingestion/scripts/extract_archive.py \
  --input multi_source_download_trials/zenodo_10310736/gyuryl2_is477-fall2023-final-project-v1.zip \
  --out-dir multi_source_processing_trials/zenodo_10310736_extracted \
  --max-files 10000 \
  --max-member-bytes 2147483648 \
  --max-total-bytes 10737418240
```

The extractor rejects paths outside the destination, duplicate member paths,
and archives that exceed the configured file-count, per-member, or total-byte
limits.

Labeled tabular conversion to `chat_messages`:

```bash
python .agents/skills/new-data-public-ingestion/scripts/tabular_to_jsonl.py \
  --input multi_source_download_trials/kaggle_iris/Iris.csv \
  --output multi_source_processing_trials/kaggle_iris.sft.jsonl \
  --source kaggle/uciml/iris \
  --target-column Species \
  --train-allowed review
```

Then profile final SFT JSONL outputs and invoke `$sft-data-validator`:

```bash
python .agents/skills/new-data-public-ingestion/scripts/quality_report_jsonl.py \
  --input multi_source_processing_trials/kaggle_iris.sft.jsonl \
  --report-md multi_source_processing_trials/kaggle_iris.quality.md
```

Historical post-download smoke tests completed before direct-SFT conversion
became mandatory:

| Source | Processor | Result |
|---|---|---|
| Zenodo zip | `extract_archive.py` | 22 files extracted with `extract_manifest.json` |
| Kaggle CSV | `tabular_to_jsonl.py` | 150 labeled rows converted |
| OpenML ARFF | `tabular_to_jsonl.py` | 150 labeled rows converted |
| Figshare XLSX | `tabular_to_jsonl.py` | 20-row smoke conversion, quality report clean |

Rerun `$sft-data-validator` on any newly materialized output; historical smoke
counts are not current validation evidence.

## Download Manifest Fields

Minimum fields:

```json
{
  "source": "huggingface",
  "repo_id": "hotpotqa/hotpot_qa",
  "requested_revision": "main",
  "resolved_revision": "1908d6afbbead072334abe2965f91bd2709910ab",
  "patterns": ["distractor/train-*.parquet", "README.md"],
  "files": [
    {
      "path": "distractor/train-00000-of-00002.parquet",
      "size_bytes": 165624177,
      "sha256": "..."
    }
  ]
}
```

Add platform-specific ids: DOI, record id, article id, file id, commit SHA,
release tag, ETag, S3 version id, or GCS generation id when available.

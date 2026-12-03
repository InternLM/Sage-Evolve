# Credential Reference

Use credentials only when the selected public service requires them. Public
datasets often work without authentication; gated or private data remains
disabled unless the user explicitly authorizes it.

## Supported variables

The scripts recognize:

- `HF_TOKEN`
- `GITHUB_TOKEN`
- `ZENODO_TOKEN`
- `FIGSHARE_TOKEN`
- `OPENML_API_KEY`
- `KAGGLE_API_TOKEN`

They also honor `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_ENDPOINT`,
and `KAGGLEHUB_CACHE` for local cache placement.

## Store and load credentials

Prefer an environment file outside the skill and repository:

```bash
chmod 600 /secure/path/data_tokens.env
export DATA_TOKENS_ENV=/secure/path/data_tokens.env
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
```

The loader first sources `DATA_TOKENS_ENV`. If it is unset, it may source the
ignored local fallback `secrets/local_tokens.env`. Copy
`secrets/local_tokens.env.example` to create a local file; never put real
values in the example.

For Kaggle, the loader sets `KAGGLE_CONFIG_DIR` to `secrets/kaggle`. Use
`KAGGLE_API_TOKEN` with `kagglehub`. The legacy Kaggle CLI instead requires a
local `kaggle.json` containing username/key credentials.

## Workspace validation record

As of 2026-07-30, this workspace had successfully tested:

| Variable | Platform | Read-only validation |
|---|---|---|
| `HF_TOKEN` | Hugging Face | Whoami and dataset download |
| `GITHUB_TOKEN` | GitHub | User endpoint and README download |
| `ZENODO_TOKEN` | Zenodo | Deposit API, search, and file download |
| `FIGSHARE_TOKEN` | Figshare | Account API, search, and file download |
| `OPENML_API_KEY` | OpenML | Iris metadata and download |
| `KAGGLE_API_TOKEN` | Kaggle | `kagglehub` Iris download |

Treat this as historical evidence, not proof that a credential is still
present or valid. Revalidate only when the current task needs that platform.

Potential future credentials include:

| Variable or file | Platform | Needed for |
|---|---|---|
| `SEMANTIC_SCHOLAR_API_KEY` | Semantic Scholar | Higher-throughput discovery |
| `DATAVERSE_API_TOKEN` | Dataverse | Account-gated academic repositories |
| `GOOGLE_APPLICATION_CREDENTIALS` or gcloud ADC | Google Cloud | BigQuery and GCS |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | AWS | Account-required S3 access |

## Verify without leaking values

Confirm only whether required variable names are present. Do not print the
environment or token values. For Hugging Face:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
python - <<'PY'
import os
import requests

r = requests.get(
    "https://huggingface.co/api/whoami-v2",
    headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
    timeout=20,
)
print(r.status_code, r.ok)
PY
```

For all supported platforms, when network access and small read-only downloads
are authorized, run:

```bash
. .agents/skills/new-data-public-ingestion/scripts/load_data_tokens.sh
python .agents/skills/new-data-public-ingestion/scripts/test_data_tokens_download.py
```

The test creates `token_download_trials/`; treat it as a run artifact, not
skill source. Review only its status manifest and ensure no credential value
appears in logs, URLs, errors, or manifests.

## Safety rules

- Never pass tokens as command-line arguments or embed them in download URLs.
- Send credentials only to the service's trusted hostname; do not forward an
  API token to a third-party file host or arbitrary direct URL.
- Never commit `local_tokens.env`, `kaggle.json`, access-token files, or cache
  directories.
- Keep credential files mode `0600` where the filesystem supports permissions.
- Avoid `set -x` while credentials are loaded.
- Store only booleans such as `token_present` in manifests, never token values.
- Redact authenticated query parameters and headers before recording errors.
- Revoke and rotate any credential that enters Git history or shared logs.

Read [download.md](download.md) for source-specific API and download commands.

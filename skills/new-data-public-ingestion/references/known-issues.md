# Known Issues

## Hugging Face Search Recall

Simple HF dataset search can miss canonical datasets:

```text
mmlu multiple choice -> 0 hits
mbpp python programming -> 0 hits
hotpotqa multi hop qa -> 0 hits
gsm8k math reasoning -> derivative repos, not openai/gsm8k
```

Use registry seeds and multiple aliases.

## HF API Path Encoding

`https://huggingface.co/api/datasets/openai%2Fgsm8k` returned 400.
Use path form:

```text
https://huggingface.co/api/datasets/openai/gsm8k
```

In query strings, URL-encode the dataset id normally.

## Split/Config Assumptions

`Muennighoff/mbpp`, config `full`, has split `test`, not `train`. Requesting
`full/train` through datasets-server returned a 500 `Unexpected error`.

Always inspect configs/splits before rows/download requests.

## Network Long Tail

HF rows API once failed with temporary DNS resolution. `HfApi().whoami()` once
stalled in TCP connect for more than 90 seconds, while direct `requests` to
`whoami-v2` succeeded.

Use explicit timeouts, retries, and alternate validation paths.

## Parquet Dependency

An initial environment had no `pyarrow` or `fastparquet`; downloaded parquet
files were valid but not readable by pandas. Installing `pyarrow` fixed GSM8K
and HotpotQA reads. The direct-SFT converters are tested with `pyarrow 22.0.0`.

Keep download and parse/normalize stages separate.

## Local-Dir Cache Noise

`huggingface_hub.snapshot_download(local_dir=...)` may create a
`.cache/huggingface` directory inside the destination. Manifest generation
should exclude these helper files unless explicitly auditing cache behavior.

The included `hf_download_dataset.py` excludes `.cache`.

## Kaggle Token Mode

The provided Kaggle token begins with `KGAT_`, which works with `kagglehub`
as `KAGGLE_API_TOKEN`. The legacy `kaggle` CLI package installed under Python
3.10 still expects `kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` and failed
with a missing `kaggle.json` error. Use `kagglehub` for this token unless the
workflow specifically needs legacy competition commands.

## Discovery Source Latency

Full-source discovery can be slowed by a single external platform. OpenML
`data/list` in particular may respond slowly or hang during body reads on this
cluster. Use `--sources` to select relevant platforms for the target, and keep
OpenML/Kaggle primarily for tabular targets unless needed.

## Still Worth Practicing

- Kaggle legacy CLI setup if `kaggle.json` is required for a workflow.
- Semantic Scholar API key behavior and rate limits.
- Dataverse token and a DOI-backed dataset download.
- BigQuery public dataset access from the cluster, including project/billing
  requirements.
- S3/GCS large-file behavior: requester-pays, anonymous access, multipart,
  interrupted downloads.
- More dataset-specific direct-SFT templates beyond `gsm8k` and `hotpotqa`.
- Contamination detection against actual benchmark held-out splits, not only
  train-vs-train or cross-dataset smoke checks.

# Configuration and input contract

`shared.json` contains the exact-case dataset allowlist and common defaults.
`rollout.json` selects the candidate API or deployed endpoint. Each dataset
configuration contains its immutable input path and complete judge policy.

The shared credential is named by `shared.json` (currently
`api_key_config: "shared_eval"`) and is read from the repository's configured
secrets file. Endpoint-specific credentials are not needed for the checked-in
datasets.

## Rollout configuration

Use one of these forms:

```json
{
  "schema_version": "1.0",
  "mode": "api",
  "api": {"api_base": "https://service.example/v1", "model": "candidate"}
}
```

```json
{
  "schema_version": "1.0",
  "mode": "deployment",
  "deployment": {"api_base": "http://deployed.example/v1", "model": "candidate"}
}
```

Both endpoints must expose an OpenAI-compatible chat-completions API. The
dataset-owned rollout prompt and generation overrides remain in the dataset
configuration; endpoint identity comes from this file.

Generate this file with `scripts/rollout_from_deployment.py` instead of editing
it by hand when the endpoint comes from `$rollout-model-deployer`. Both the
local vLLM and SGLang launchers expose an OpenAI-compatible server, and the
bridge maps that server metadata to these fields:

| Deployer artifact | rollout.json field |
| --- | --- |
| routed proxy base URL (`proxy_url`) | `deployment.api_base` |
| served model id (`routed_model_id` / `--model`) | `deployment.model` |

The bridge only emits a config when the deployer status is `registered` or
`ready`, and never copies credentials into it.

## Dataset configuration

Required top-level fields are `schema_version`, `dataset_id`, `input`, and
`judge`. The judge object must explicitly define `system_prompt`,
`prompt_template`, `rubric`, `input_mode`, `response_format`, and
`pass_threshold`. Optional sections are `sampling`, `fields`, `metadata_fields`,
`metadata_optional_fields`, `distribution`, and rollout generation settings.

`dataset_id` must exactly match an entry in `shared.json`'s
`enabled_datasets`. `input` may be absolute or relative to the dataset config.
Use a new output directory for every run.

Supported judge modes are:

- `full_messages`: judge receives the rollout messages, reference, and candidate.
- `prompt_answer_reference`: judge receives a short question, answer, and reference.
- `translation_source_reference`: judge receives source language, target language,
  source text, reference, and candidate.

Supported response formats are `structured_json`, `correct_incorrect`,
`gemba_da`, `ifmtbench`, `academiceval_pairwise`, and `multichallenge`. The runner validates the response and recomputes
`passed` from the configured threshold. Use `metadata_optional_fields` when a
dataset places constraint-specific fields only on rows that activate that
constraint.

`answer_reference` judge mode sends only the reference and candidate through
the configured prompt template. AcademicEval uses it for the official
pairwise scientific-writing rubric, so the long rollout prompt is not repeated
in the judge request.

DiscoX does not use the generic judge at all: it runs through `scripts/discox_metric_s.py`. Its dataset-config `judge` block only carries the endpoint, model, and API key; the `system_prompt`/`prompt_template`/`rubric` placeholders satisfy validation but are unused because that script builds the official prompt from checksum-verified upstream source.

## Input JSONL

Each non-empty line is an object with a unique non-empty `id` and either
`messages` or `prompt`:

```json
{"id":"item-001","prompt":"question","reference":"answer"}
```

`messages` takes precedence when both are present. Message roles and content
must be non-empty strings. `reference` may be any JSON value. `metadata`, when
present, must be an object. Dataset-specific field mappings and required
annotations belong in that dataset's reference document.

For translation rows, configure `fields` and provide the source/target language
fields required by the selected judge mode. For a short judge question, provide
`judge_prompt` or configure `judge.judge_prompt_from`.

Sampling is deterministic: when `max_samples` is smaller than the input, rows
are ranked by SHA-256 of `seed:id`. Distribution uses the `pdp_disk_mq` backend;
total concurrency is approximately
`num_processes * min(batch_size, phase.max_workers)`.

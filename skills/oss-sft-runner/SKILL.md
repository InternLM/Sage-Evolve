---
name: oss-sft-runner
description: Prepare, validate, and launch one supervised fine-tuning run via bash on five supported frameworks (xtuner, verl, slime, miles, and areal; one independent reference file per backend) for a task-supplied base model and immutable data recipe. Converts or wires the frozen recipe into the framework's native data format, pins the launch surface, checks local GPU resources, launches training via `launch_oss_sft.sh` + `run_<framework>_sft.sh`, exports a validated HuggingFace checkpoint (including stop-token adjustment) for `LightweightTrainMonitor`, and returns the exact launch record.
---

# OSS Training Runner

Execute one training iteration on a configured training framework (`xtuner`, `verl`,
`slime`, `miles`, `areal`) behind one platform-neutral bash launcher
(`templates/launch_oss_sft.sh`) and one handoff contract (`train_submission.json`
+ `frozen_train_config.json`), so `LightweightTrainMonitor` and downstream
evaluation stages work identically across all five frameworks.

Monitoring after launch and final-checkpoint evaluation are outside this skill's scope.

## 1. Select the framework backend

Read `inputs.training.framework` from `context.json` and read **only** that
backend's reference file (reject unset or unknown values):

| Role | `xtuner` | `verl` | `slime` | `miles` | `areal` |
| --- | --- | --- | --- | --- | --- |
| Reference | [`references/xtuner.md`](references/xtuner.md) | [`references/verl.md`](references/verl.md) | [`references/slime.md`](references/slime.md) | [`references/miles.md`](references/miles.md) | [`references/areal.md`](references/areal.md) |
| Data prep / converter | Patch `metas/train_meta.json` from recipe | `scripts/jsonl_to_verl_parquet.py` | `scripts/jsonl_to_slime_jsonl.py` | `scripts/jsonl_to_slime_jsonl.py --framework miles` | `scripts/jsonl_to_areal_dataset.py` |
| Dataset artifact | `metas/train_meta.json` | `data/train.parquet` | `data/train.jsonl` | `data/train.jsonl` | `data/train_areal` (HF Arrow dir) |
| Recipe / conversion manifest | `results/data_recipe.json` | `data/train_parquet_manifest.json` | `data/train_jsonl_manifest.json` | `data/train_jsonl_manifest.json` | `data/train_areal_manifest.json` |
| Run script template | `templates/run_xtuner_sft.sh` | `templates/run_verl_sft.sh` | `templates/run_slime_sft.sh` | `templates/run_miles_sft.sh` | `templates/run_areal_sft.sh` |
| In-run entrypoint | — | — | — | — | `scripts/train_areal_sft.py` |
| Post-training HF exporter | `scripts/export_xtuner_hf_checkpoint.py` | `scripts/export_verl_hf_checkpoint.py` | `scripts/export_slime_hf_checkpoint.py` | `scripts/export_slime_hf_checkpoint.py --framework miles` | `scripts/export_areal_hf_checkpoint.py` |
| Launch env / args | `configs/xtuner_sft.{env,args}` | `configs/verl_sft.{env,args}` | `configs/slime_sft.{env,args}` | `configs/miles_sft.{env,args}` | `configs/areal_sft.{env,args}` |
| Extra frozen config | `configs/train_config.py`, optional `metas/train_meta.json` | — | `configs/slime_model.sh` (`MODEL_ARGS`) | `configs/miles_model.py` (`model_args()`) | — (optional `AREAL_CONFIG_FILE`) |
| Extra campaign inputs | `framework_root` (or `xtuner_path`), optional `config_template`, `meta_template` | `framework_root` | `framework_root`, `megatron_root`, `model_args_file`, `torch_dist_root` | `framework_root`, `megatron_root`, `model_args_file`, `torch_dist_root` | `framework_root` |

Two shared helper modules must be copied next to their importers in
`iter_NNN/scripts/` and hashed into the frozen manifest: `recipe_common.py`
(imported by the converters) and `hf_export_common.py` (imported by the
exporters). `templates/launch_oss_sft.sh` is shared by all five backends.

## 2. Inspect model, pin checkout & prepare workspace

1. Inspect `inputs.base_model` (`config.json`, tokenizer config, chat template,
   `generation_config.json`) to verify architecture support and supervised stop
   tokens (`eos_token_id` / `pad_token_id`).
2. Pin `inputs.training.framework_root` (and `megatron_root` for `slime`/`miles`)
   and record version, commit, entrypoint, and verified config keys in
   `iter_NNN/results/framework_surface.json`. Never guess config keys from memory.
3. Create iteration-owned directories (`configs/`, `data/`, `metas/`, `scripts/`,
   `logs/`, `results/`, `checkpoints/`) and copy the backend's scripts from
   `${CANONICAL_SKILLS_ROOT}/oss-sft-runner/scripts/` into `iter_NNN/scripts/`:
   - `templates/launch_oss_sft.sh`, `templates/run_<fw>_sft.sh`
   - `export_<fw>_hf_checkpoint.py` (for `miles`: `export_slime_hf_checkpoint.py`) + `hf_export_common.py`
   - Converter + `recipe_common.py` (for `verl`/`slime`/`miles`/`areal`)
   - `train_areal_sft.py` (for `areal`)

## 3. Prepare or convert the frozen recipe

- **`xtuner`**: copy `meta_template` into `iter_NNN/metas/train_meta.json`,
  point it at the exact ordered immutable shards in `data_recipe.json`, and
  reconcile counts.
- **`verl` / `slime` / `miles` / `areal`**: run the backend's converter with
  explicit ordered `--input` shards, mandatory `--reasoning-mode`
  (`inline_think` | `field` | `drop`), `--tokenizer`, `--max-length`, and
  `--expected-rows`. Reconcile the conversion manifest against `data_recipe.json`
  and keep the converted dataset immutable after launch.

## 4. Check GPU resources, freeze launch surface & validate

1. Record local GPU capacity:
   `nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv | tee iter_NNN/logs/gpu_check.log`
2. Write `iter_NNN/configs/<fw>_sft.env`, `iter_NNN/configs/<fw>_sft.args`, and
   any backend-specific frozen config using absolute paths. Ensure in-config
   topology matches `NODE_COUNT` × `GPUS_PER_NODE` without silently altering
   scientific hyperparameters (`global_batch_size`, `sequence_length`, `lr`,
   `epochs`, `seed`). For single-GPU (`preferred_gpus == minimum_gpus == 1`) or
   single-node (`8`) smoke runs, set `NODE_COUNT=1` and `GPUS_PER_NODE=1` (or
   `8`) with matching TP/PP/CP=1 and micro-batch / gradient accumulation.
3. Set `EXPORT_EOS_TOKEN_IDS` (and optional `EXPORT_PAD_TOKEN_ID`) in
   `<fw>_sft.env` when a Base checkpoint's `config.json` `eos_token_id` differs
   from the supervised chat turn terminator. The backend's exporter runs fatally
   on `NODE_RANK == 0` after training to publish `checkpoints/hf-<step>/` with
   complete metadata, `model.safetensors.index.json`, and `generation_config.json`.
4. Validate before launch: `bash -n` on shell scripts, `python3 -m py_compile`
   on Python scripts/configs, `python3 -m json.tool` on manifests, backend
   cross-checks from the reference file, and confirm no live PID in
   `iter_NNN/logs/train.pid`.

## 5. Launch & record handoff artifacts

```bash
set -o pipefail
JOB_NAME="${FRAMEWORK}-sft-${ITERATION}-$(date -u +%Y%m%dT%H%M%SZ)" \
RUN_SCRIPT="${ITERATION_DIR}/scripts/run_${FRAMEWORK}_sft.sh" \
LAUNCH_ENV_FILE="${ITERATION_DIR}/configs/${FRAMEWORK}_sft.env" \
LAUNCH_ARGS_FILE="${ITERATION_DIR}/configs/${FRAMEWORK}_sft.args" \
TRAIN_LOG_FILE="${ITERATION_DIR}/logs/train.log" \
PID_FILE="${ITERATION_DIR}/logs/train.pid" \
EXIT_CODE_FILE="${ITERATION_DIR}/logs/train.exit_code" \
NODE_COUNT="${NODE_COUNT:-1}" \
NODE_RANK="${NODE_RANK:-0}" \
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
  bash "${ITERATION_DIR}/scripts/launch_oss_sft.sh" 2>&1 | tee "${ITERATION_DIR}/logs/launch.log"
```

(Pass `--foreground` for synchronous manual runs.)

After launch, write both required handoff artifacts and return `waiting`:

1. **`iter_NNN/results/train_submission.json`**:
   `iteration`, `framework`, `launcher: "local_bash"`, `base_model_path`,
   `status`, `failure_class`, `job_id`, `job_name`, `pid`, `pgid`,
   `pid_start_ticks`, `pid_file`, `exit_code_path`, `train_log_path`,
   `config_path`, `meta_path`, `data_path`, `launch_script`, `submit_script`,
   `train_script`, `work_dir`, `log_path`, `resource_plan`, `started_at`,
   `submission_output_path`.
2. **`iter_NNN/results/frozen_train_config.json`** (read-only, `chmod 444`):
   `artifact_type: "frozen_train_config"`, `"frozen": true`, `framework`,
   `launcher: "local_bash"`, `job_id`, `job_name`, `pid`, `exit_code_path`,
   `train_log_path`, `base_model_path`, `work_dir`, `framework_surface`,
   `resource_plan`, `frozen_scientific_settings`, and iteration-relative `path`
   + `sha256` for every frozen config, dataset/manifest, script, and shared
   helper module (`recipe_common.py`, `hf_export_common.py`).

# AReaL SFT backend

Pin the surface against `inputs.training.framework_root` before generating
launch files. AReaL runs here strictly in **SPMD mode (`AREAL_SPMD_MODE=1`)
under `torchrun`**, with `scheduler.type=null`.

## 1. Surface identity

| | Value | Location |
| --- | --- | --- |
| Trainer class | `areal.trainer.sft_trainer.SFTTrainer` | `areal/trainer/sft_trainer.py` |
| Frozen entrypoint | `iter_NNN/scripts/train_areal_sft.py` | copied from `scripts/train_areal_sft.py` |
| Launcher | `AREAL_SPMD_MODE=1 torchrun` via `templates/run_areal_sft.sh` | `areal/utils/environ.py` |
| Config mechanism | OmegaConf structured `SFTConfig` (`configs/areal_sft.args`, one `key=value` per line) | `areal/api/cli_args.py` |
| Training engines | `fsdp` (FSDP2), `megatron`, `archon` via `actor.backend` | `areal/api/alloc_mode.py` |
| Native HF save | `Saver` writing `<fileroot>/checkpoints/<user>/<exp>/<trial>/default/epoch<E>epochstep<S>globalstep<G>` | `areal/utils/saver.py` |

```bash
ls "${AREAL_ROOT}/areal/trainer/sft_trainer.py" "${AREAL_ROOT}/areal/api/cli_args.py" "${AREAL_ROOT}/areal/utils/saver.py"
grep -m1 '^version' "${AREAL_ROOT}/pyproject.toml"
git -c safe.directory="${AREAL_ROOT}" -C "${AREAL_ROOT}" rev-parse HEAD
```

**Rejected surfaces**: single-controller mode (`AREAL_SPMD_MODE=0` /
`scheduler.type != null`) and deprecated `allocation_mode`.

## 2. Data contract

Pre-tokenize the frozen JSONL recipe into a HuggingFace Arrow directory
(`input_ids` + unshifted `loss_mask`, loaded via `datasets.load_from_disk()`,
copy `recipe_common.py` alongside `jsonl_to_areal_dataset.py`):

```bash
python3 "${ITERATION_DIR}/scripts/jsonl_to_areal_dataset.py" \
  --input /path/to/recipe/shard-00000.jsonl \
  --source-manifest "${ITERATION_DIR}/results/data_recipe.json" \
  --output "${ITERATION_DIR}/data/train_areal" \
  --manifest "${ITERATION_DIR}/data/train_areal_manifest.json" \
  --reasoning-mode inline_think \
  --tokenizer /path/to/base-model \
  --max-length 40960 \
  --on-overlong block \
  --batch-size 32 \
  --on-dropped-tail report
```

- `--tokenizer` is mandatory; assistant turns with `loss: false` are masked
  natively, and turn boundaries are verified against the base chat template.
- Avoid output paths containing built-in benchmark keywords (`gsm8k`, `swe`,
  etc.) which hijack `_get_custom_dataset()`.
- `drop_last=True` drops `rows % batch_size` rows per epoch.

## 3. Launch spec template

`configs/areal_sft.env`:

```bash
AREAL_ROOT=/path/to/AReaL
AREAL_ENTRYPOINT=/path/to/experiments/campaign/iter_001/scripts/train_areal_sft.py
TRAIN_WORK_DIR=/path/to/experiments/campaign/iter_001/checkpoints
BASE_MODEL_PATH=/path/to/base-model
RECIPE_MANIFEST=/path/to/experiments/campaign/iter_001/data/train_areal_manifest.json
EXPORT_SCRIPT=/path/to/experiments/campaign/iter_001/scripts/export_areal_hf_checkpoint.py
EXPORT_HF=1
EXPORT_STEPS=all
EXPORT_EOS_TOKEN_IDS=
MASTER_PORT=29500
GPUS_PER_NODE=8
```

`configs/areal_sft.args` (example, 4 nodes × 8 GPUs, `dp=4, cp/sp=8`):

```text
experiment_name=campaign-areal-sft
trial_name=iter_001
seed=42
enable_offload=false
total_train_epochs=1
tokenizer_path=/path/to/base-model
cluster.n_nodes=4
cluster.n_gpus_per_node=8
cluster.fileroot=/path/to/experiments/campaign/iter_001/checkpoints/.areal-fileroot
cluster.name_resolve.type=nfs
cluster.name_resolve.nfs_record_root=/path/to/experiments/campaign/iter_001/checkpoints/.areal-name-resolve
scheduler.type=null
actor.backend=fsdp:d4p1t1c8
actor.experiment_name=campaign-areal-sft
actor.trial_name=iter_001
actor.path=/path/to/base-model
actor.init_from_scratch=false
actor.gradient_checkpointing=true
actor.disable_dropout=true
actor.dtype=bfloat16
actor.optimizer_dtype=float32
actor.attn_impl=flash_attention_2
actor.mb_spec.max_tokens_per_mb=40960
actor.optimizer.type=adam
actor.optimizer.lr=1e-5
actor.optimizer.weight_decay=0.0
actor.optimizer.beta1=0.9
actor.optimizer.beta2=0.95
actor.optimizer.eps=1e-8
actor.optimizer.lr_scheduler_type=cosine
actor.optimizer.min_lr_ratio=0.0
actor.optimizer.warmup_steps_proportion=0.03
actor.optimizer.gradient_clipping=1.0
train_dataset.path=/path/to/experiments/campaign/iter_001/data/train_areal
train_dataset.type=sft
train_dataset.batch_size=32
train_dataset.shuffle=true
train_dataset.drop_last=true
train_dataset.pin_memory=true
train_dataset.num_workers=4
saver.experiment_name=campaign-areal-sft
saver.trial_name=iter_001
saver.fileroot=/path/to/experiments/campaign/iter_001/checkpoints/.areal-fileroot
saver.freq_epochs=1
saver.freq_steps=null
saver.freq_secs=null
recover.mode=disabled
recover.experiment_name=campaign-areal-sft
recover.trial_name=iter_001
recover.fileroot=/path/to/experiments/campaign/iter_001/checkpoints/.areal-fileroot
evaluator.experiment_name=campaign-areal-sft
evaluator.trial_name=iter_001
evaluator.fileroot=/path/to/experiments/campaign/iter_001/checkpoints/.areal-fileroot
evaluator.freq_epochs=null
evaluator.freq_steps=null
evaluator.freq_secs=null
stats_logger.experiment_name=campaign-areal-sft
stats_logger.trial_name=iter_001
stats_logger.fileroot=/path/to/experiments/campaign/iter_001/checkpoints/.areal-fileroot
stats_logger.wandb.mode=disabled
stats_logger.swanlab.mode=disabled
stats_logger.trackio.mode=disabled
```

## 4. HF checkpoint export & known traps

- `run_areal_sft.sh` runs `export_areal_hf_checkpoint.py` on `NODE_RANK == 0`
  to atomically move `epoch<E>epochstep<S>globalstep<G>` → `hf-<G + 1>`,
  back-fill metadata, synthesize `model.safetensors.index.json`, and write
  `generation_config.json` from `EXPORT_EOS_TOKEN_IDS`.
- **Traps**: `experiment_name` must not contain `_` or `/`, and `trial_name`
  must not contain `-` or `/`; `d * p * t * c` in `actor.backend` must equal
  `NODE_COUNT * GPUS_PER_NODE`; `train_dataset.batch_size` must be divisible by
  `dp_size`; if `total_train_steps=K` stops mid-epoch, set `saver.freq_steps` to
  hit step `K` or no checkpoint will be saved.

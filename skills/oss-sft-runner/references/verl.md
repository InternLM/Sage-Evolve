# verl SFT backend

Pin the surface against `inputs.training.framework_root` before generating
launch files (verl changed its entrypoint and config keys between releases).

## 1. Surface identity

| | Current (engine-based) | Legacy (FSDP-only) |
| --- | --- | --- |
| Entrypoint | `verl.trainer.sft_trainer` | `verl.trainer.fsdp_sft_trainer` |
| Config file | `verl/trainer/config/sft_trainer_engine.yaml` | `verl/trainer/config/sft_trainer.yaml` |
| Model path key | `model.path` | `model.partial_pretrain` |
| Multi-turn key | `data.messages_key=messages` | `data.multiturn.enable=true` + `data.multiturn.messages_key=messages` |
| Backend / SP | `engine=fsdp`, `engine.ulysses_sequence_parallel_size` | `model.fsdp_config.*`, `ulysses_sequence_parallel_size` |
| Remove padding | `model.use_remove_padding` | `use_remove_padding` |
| Checkpoint contents | `checkpoint.save_contents` | `trainer.checkpoint.save_contents` |

```bash
ls "${VERL_ROOT}/verl/trainer/sft_trainer.py" "${VERL_ROOT}/verl/trainer/fsdp_sft_trainer.py" 2>/dev/null
cat "${VERL_ROOT}/verl/version/version" 2>/dev/null
git -C "${VERL_ROOT}" rev-parse HEAD 2>/dev/null
```

**Rejected surface**: do not use `sft_trainer_ray.py` (Ray single-controller);
use `torchrun` via `templates/run_verl_sft.sh`.

## 2. Data contract

Convert the frozen JSONL recipe to Parquet (copy `recipe_common.py` alongside
`jsonl_to_verl_parquet.py`):

```bash
python3 "${ITERATION_DIR}/scripts/jsonl_to_verl_parquet.py" \
  --input /path/to/recipe/shard-00000.jsonl \
  --source-manifest "${ITERATION_DIR}/results/data_recipe.json" \
  --output "${ITERATION_DIR}/data/train.parquet" \
  --manifest "${ITERATION_DIR}/data/train_parquet_manifest.json" \
  --reasoning-mode inline_think \
  --tokenizer /path/to/base-model \
  --max-length 65536 \
  --on-overlong block
```

- Stock multi-turn dataset supervises every assistant turn; per-turn
  `loss: false` blocks unless a reviewed `data.custom_cls` is configured.
- `data.truncation=error` aborts on overlong rows; resolve length at conversion time.

## 3. Launch spec template

`configs/verl_sft.env`:

```bash
VERL_ROOT=/path/to/verl
VERL_ENTRYPOINT=verl.trainer.sft_trainer
TRAIN_WORK_DIR=/path/to/experiments/campaign/iter_001/checkpoints
BASE_MODEL_PATH=/path/to/base-model
EXPORT_SCRIPT=/path/to/experiments/campaign/iter_001/scripts/export_verl_hf_checkpoint.py
EXPORT_HF=1
EXPORT_STEPS=latest
EXPORT_EOS_TOKEN_IDS=
MASTER_PORT=29500
GPUS_PER_NODE=8
```

`configs/verl_sft.args` (current surface, 1 node × 8 GPUs):

```text
data.train_files=/path/to/experiments/campaign/iter_001/data/train.parquet
data.val_files=null
data.messages_key=messages
data.max_length=65536
data.truncation=error
data.train_batch_size=32
data.micro_batch_size_per_gpu=1
data.use_dynamic_bsz=True
data.max_token_len_per_gpu=65536
data.pad_mode=no_padding
model.path=/path/to/base-model
model.use_remove_padding=True
model.enable_gradient_checkpointing=True
engine=fsdp
engine.ulysses_sequence_parallel_size=8
engine.dtype=bfloat16
optim.lr=1e-5
optim.lr_scheduler_type=cosine
optim.lr_warmup_steps_ratio=0.03
optim.weight_decay=0.0
optim.clip_grad=1.0
trainer.default_local_dir=/path/to/experiments/campaign/iter_001/checkpoints
trainer.project_name=campaign
trainer.experiment_name=iter_001
trainer.total_epochs=1
trainer.nnodes=1
trainer.n_gpus_per_node=8
trainer.seed=42
trainer.save_freq=-1
trainer.test_freq=-1
trainer.max_ckpt_to_keep=1
trainer.logger=["console"]
trainer.resume_mode=disable
checkpoint.save_contents=["model","optimizer","extra"]
```

## 4. HF checkpoint export & known traps

- Native layout: `global_step_<N>/[actor/]{model_world_size_*.pt, huggingface/}`.
- `run_verl_sft.sh` calls `export_verl_hf_checkpoint.py --verl-root "${VERL_ROOT}"`
  on `NODE_RANK == 0`, running `verl.model_merger merge` (or legacy
  `scripts/model_merger.py`), back-filling metadata, synthesizing
  `model.safetensors.index.json`, writing `generation_config.json` from
  `EXPORT_EOS_TOKEN_IDS`, and atomically renaming `.hf-<N>.partial` → `hf-<N>`.
- **Traps**: `trainer.nnodes`/`n_gpus_per_node` must equal actual topology;
  keep `trainer.logger=["console"]` and `trainer.resume_mode=disable`; ensure
  `ulysses_sequence_parallel_size` divides attention heads; verify tokenizer has
  a `chat_template`.

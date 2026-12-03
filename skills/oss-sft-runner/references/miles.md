# miles SFT backend

Pin the surface against `inputs.training.framework_root` and
`inputs.training.megatron_root` before generating launch files. miles is a
**Ray application over Megatron-LM** where SFT replays supervised conversations
through `miles.rollout.sft_rollout.generate_rollout`.

## 1. Surface identity

| | Value | Location |
| --- | --- | --- |
| Entrypoint | `train_async.py` (submitted via `ray job submit` to an in-run Ray cluster) | repo root |
| Model definition | Python module `scripts/models/<model>.py` exposing `model_args() -> str` | `configs/miles_model.py` |
| SFT rollout | `miles.rollout.sft_rollout.generate_rollout` | `miles/rollout/sft_rollout.py` |
| Loss mask families | `qwen`, `qwen3`, `distill_qwen` | `miles/utils/mask_utils.py` |
| Base-model conversion | `tools/convert_hf_to_torch_dist.py` (cached under `TORCH_DIST_ROOT`) | `tools/` |
| Native HF export | `--save-hf <work_dir>/.miles-hf-export/rollout_{rollout_id}` (writes `.complete` marker) | `miles/backends/megatron_utils/hf_export.py` |
| Accelerator selector | `MILES_ACCELERATOR` in `{cuda, tpu}` (unset = `cuda`) | `miles/platforms/__init__.py` |

```bash
ls "${MILES_ROOT}/train_async.py" "${MILES_ROOT}/tools/convert_hf_to_torch_dist.py" "${MILES_ROOT}/miles/rollout/sft_rollout.py"
git -c safe.directory="${MILES_ROOT}" -C "${MILES_ROOT}" rev-parse HEAD
git -C "${MEGATRON_ROOT}" rev-parse HEAD
```

**Rejected surfaces**: do not use `train.py` (imports `sglang.srt.constants` at
module scope), never submit to an external Ray cluster, and never run
`train_async.py` under `torchrun`.

## 2. Data contract

Convert the frozen JSONL recipe (copy `recipe_common.py` alongside `jsonl_to_slime_jsonl.py`):

```bash
python3 "${ITERATION_DIR}/scripts/jsonl_to_slime_jsonl.py" \
  --framework miles \
  --loss-mask-type qwen3 \
  --input /path/to/recipe/shard-00000.jsonl \
  --source-manifest "${ITERATION_DIR}/results/data_recipe.json" \
  --output "${ITERATION_DIR}/data/train.jsonl" \
  --manifest "${ITERATION_DIR}/data/train_jsonl_manifest.json" \
  --reasoning-mode inline_think \
  --tokenizer /path/to/base-model \
  --max-length 40960 \
  --on-overlong block \
  --rollout-batch-size 32 \
  --on-dropped-tail report
```

- Never pass `--apply-chat-template`: `sft_rollout` needs the raw message list.
- Per-turn `loss: false` maps to `step_loss_mask: 0` (subtract-only; fully masked
  rows block). `distill_qwen` requires a single user+assistant pair.
- `rows % rollout_batch_size` rows are dropped per epoch; `rows < rollout_batch_size`
  is fatal.

## 3. Launch spec template

Copy `scripts/models/<model>.py` to `configs/miles_model.py` and cross-check
`--num-layers`, `--hidden-size`, `--ffn-hidden-size`, `--num-attention-heads`,
`--num-query-groups`, `--vocab-size`, `--kv-channels`, `--rotary-base`,
`--norm-epsilon` against the base `config.json`.

`configs/miles_sft.env`:

```bash
MILES_ROOT=/path/to/miles
MEGATRON_ROOT=/path/to/Megatron-LM-miles
TRAIN_WORK_DIR=/path/to/experiments/campaign/iter_001/checkpoints
BASE_MODEL_PATH=/path/to/base-model
MODEL_ARGS_FILE=/path/to/experiments/campaign/iter_001/configs/miles_model.py
TORCH_DIST_ROOT=/path/to/shared/torch_dist
EXPORT_SCRIPT=/path/to/experiments/campaign/iter_001/scripts/export_slime_hf_checkpoint.py
EXPORT_HF=1
EXPORT_STEPS=all
EXPORT_EOS_TOKEN_IDS=
GPUS_PER_NODE=8
RAY_PORT=6379
RAY_DASHBOARD_PORT=8265
```

`configs/miles_sft.args` (example, 4 nodes × 8 GPUs):

Both `--save` and `--save-hf` must be strict descendants of `TRAIN_WORK_DIR`
(pre-check with `bash scripts/run_miles_sft.sh --check-save-paths <train_work_dir> <launch_args_file>`):

```text
--actor-num-nodes 4
--actor-num-gpus-per-node 8
--prompt-data /path/to/experiments/campaign/iter_001/data/train.jsonl
--input-key messages
--loss-mask-type qwen3
--rollout-shuffle
--num-epoch 1
--rollout-batch-size 32
--global-batch-size 32
--micro-batch-size 1
--rollout-function-path miles.rollout.sft_rollout.generate_rollout
--loss-type sft_loss
--calculate-per-token-loss
--disable-compute-advantages-and-returns
--debug-train-only
--hf-checkpoint /path/to/base-model
--save /path/to/experiments/campaign/iter_001/checkpoints/megatron
--save-interval 15
--save-hf /path/to/experiments/campaign/iter_001/checkpoints/.miles-hf-export/rollout_{rollout_id}
--tensor-model-parallel-size 2
--sequence-parallel
--pipeline-model-parallel-size 1
--context-parallel-size 4
--recompute-granularity full
--recompute-method uniform
--recompute-num-layers 1
--use-dynamic-batch-size
--max-tokens-per-gpu 10240
--optimizer adam
--lr 1e-5
--lr-decay-style cosine
--min-lr 0.0
--lr-warmup-iters 0
--weight-decay 0.0
--adam-beta1 0.9
--adam-beta2 0.999
--seed 42
--attention-dropout 0.0
--hidden-dropout 0.0
--accumulate-allreduce-grads-in-fp32
--attention-softmax-in-fp32
--attention-backend flash
```

## 4. HF checkpoint export & known traps

- `run_miles_sft.sh` converts HF → `torch_dist` once on node 0 (fingerprinted by
  `config.json + model_args()`, cached under `TORCH_DIST_ROOT`, passed as
  `--ref-load` automatically; never set `--load` or `--ref-load` in `.args`).
- miles writes `rollout_<id>` in place and logs (does not raise) export errors,
  writing `.complete` only when all ranks finish. `export_slime_hf_checkpoint.py
  --framework miles` refuses any `rollout_<id>` without `.complete`, then
  atomically publishes it as `hf-<id + 1>` with complete metadata,
  `model.safetensors.index.json`, and `generation_config.json`.
- **Traps**: leave `MILES_ACCELERATOR` unset on CUDA (`auto` raises `ValueError`);
  omitting `--save-interval` saves nothing; never set both `--num-epoch` and
  `--num-rollout`; if an image's `sglang` predates `--attn-dp-size`, point
  `SGLANG_OVERLAY` at a `sitecustomize.py` registering
  `--attn-dp-size=1` on `ServerArgs.add_cli_args`; if offline SFT hits
  `No common field 'enable_prefill_weight_versions'`, pair `--debug-train-only`
  with `--debug-skip-weight-update` (when supported by the pinned checkout).

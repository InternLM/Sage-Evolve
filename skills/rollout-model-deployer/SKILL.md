---
name: rollout-model-deployer
description: Discover, launch, verify, and tear down local OpenAI-compatible inference servers using vLLM or SGLang for a HuggingFace checkpoint or model ID. Use when self-evaluation or rollout work needs a healthy local OpenAI-compatible endpoint without duplicate launches, and tear it down cleanly after evaluation completes.
---

# Rollout Model Deployer

Manage local OpenAI-compatible **vLLM** and **SGLang** inference servers for
checkpoints or HuggingFace model IDs, returning verified endpoint readiness
evidence (`server.json`, `server.pid`, `server.log`) and cleanly freeing GPUs
after evaluation completes.

## Scripts

| Script | Purpose |
| --- | --- |
| `scripts/start_vllm_server.sh` | Launch a local `vllm.entrypoints.openai.api_server` (background or `--foreground`), with duplicate-PID guard, `DRY_RUN=1`, and optional `WAIT_READY=1` readiness polling |
| `scripts/start_sglang_server.sh` | Launch a local `sglang.launch_server` (background or `--foreground`), with the same env/metadata contract |
| `scripts/stop_server.sh` | Gracefully stop a launched server by `--run-dir` or `--pid-file` (SIGTERM → SIGKILL fallback), update `server.json`, and remove `server.pid` |

## 1. Reuse Before Launching

Before starting a new server, check whether an existing healthy endpoint already
serves the exact target model:

```bash
curl -fsS "http://${HOST:-127.0.0.1}:${PORT:-8000}/v1/models"
```

- **Ready**: the exact served model ID is listed and a minimal chat completion
  succeeds → reuse it without launching a duplicate.
- **Absent / Stopped**: launch a new server on a free port with an explicit
  `CUDA_VISIBLE_DEVICES` and `TENSOR_PARALLEL_SIZE`.
- **Unhealthy**: inspect `server.log`, stop the stale PID with `stop_server.sh`,
  then relaunch cleanly.

## 2. Dry-Run and Launch

Always preview with `DRY_RUN=1` first to verify the model path, served name,
GPU count, port, and command flags:

### vLLM

```bash
DRY_RUN=1 \
DEPLOY_MODEL_PATH=/abs/path/to/checkpoint/hf-100 \
DEPLOY_MODEL_NAME=my-sft-iter001 \
HOST=127.0.0.1 PORT=8000 \
CUDA_VISIBLE_DEVICES=0,1,2,3 TENSOR_PARALLEL_SIZE=4 \
RUN_DIR=/abs/path/to/iter_001/logs/rollout_server \
  bash skills/rollout-model-deployer/scripts/start_vllm_server.sh

# Launch in background and wait until /v1/models advertises DEPLOY_MODEL_NAME:
WAIT_READY=1 \
DEPLOY_MODEL_PATH=/abs/path/to/checkpoint/hf-100 \
DEPLOY_MODEL_NAME=my-sft-iter001 \
HOST=127.0.0.1 PORT=8000 \
CUDA_VISIBLE_DEVICES=0,1,2,3 TENSOR_PARALLEL_SIZE=4 \
RUN_DIR=/abs/path/to/iter_001/logs/rollout_server \
  bash skills/rollout-model-deployer/scripts/start_vllm_server.sh
```

### SGLang

```bash
WAIT_READY=1 \
DEPLOY_MODEL_PATH=/abs/path/to/checkpoint/hf-100 \
DEPLOY_MODEL_NAME=my-sft-iter001 \
HOST=127.0.0.1 PORT=8000 \
CUDA_VISIBLE_DEVICES=0,1,2,3 TENSOR_PARALLEL_SIZE=4 \
RUN_DIR=/abs/path/to/iter_001/logs/rollout_server \
  bash skills/rollout-model-deployer/scripts/start_sglang_server.sh
```

Optional environment variables supported by both launchers:
- `VENV_ACTIVATE` or `CONDA_SH` + `CONDA_ENV`: activate an isolated serving environment before launch.
- `MAX_MODEL_LEN` (vLLM) / `CONTEXT_LENGTH` (SGLang), `GPU_MEMORY_UTILIZATION` (vLLM) / `MEM_FRACTION_STATIC` (SGLang), `DTYPE`, `TRUST_REMOTE_CODE`, `EXTRA_ARGS`.
- `READY_TIMEOUT` (default `600`s) and `READY_INTERVAL` (default `5`s).

## 3. Handoff Artifacts

Each launch writes three files under `RUN_DIR`:
- `server.pid`: process group leader PID (used by the duplicate-launch guard and `stop_server.sh`).
- `server.log`: combined stdout/stderr of the inference server.
- `server.json`: machine-readable deployment record (`status`, `backend`, `model_name`, `model_path`, `api_base`, `host`, `port`, `tensor_parallel_size`, `pid`, `pid_file`, `log_file`, `started_at`).

Pass `server.json` directly to `oss-eval-runner`'s bridge:

```bash
python3 skills/oss-eval-runner/scripts/rollout_from_deployment.py \
  --registration-file /abs/path/to/iter_001/logs/rollout_server/server.json \
  --output /abs/path/to/iter_001/results/rollout.json \
  --probe
```

## 4. Mandatory Teardown

After evaluation completes and `eval_record.json` is recorded, always tear down
the local server to release GPUs:

```bash
bash skills/rollout-model-deployer/scripts/stop_server.sh \
  --run-dir /abs/path/to/iter_001/logs/rollout_server
```

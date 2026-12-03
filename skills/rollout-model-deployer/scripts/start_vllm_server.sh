#!/bin/bash
# Start a local OpenAI-compatible vLLM server for a checkpoint or HF model.
#
# Required environment:
#   DEPLOY_MODEL_PATH      Local checkpoint directory or HuggingFace model ID
# Optional environment:
#   DEPLOY_MODEL_NAME      Served model name (default: basename of DEPLOY_MODEL_PATH)
#   HOST                   Bind host (default: 127.0.0.1)
#   PORT                   Bind port (default: 8000)
#   TENSOR_PARALLEL_SIZE   Number of GPUs for TP (default: count of CUDA_VISIBLE_DEVICES or 1)
#   GPU_MEMORY_UTILIZATION Fraction of GPU memory for vLLM (default: 0.90)
#   MAX_MODEL_LEN          Optional --max-model-len override
#   DTYPE                  Optional --dtype override (e.g. bfloat16, auto)
#   TRUST_REMOTE_CODE      1 to pass --trust-remote-code (default: 1)
#   EXTRA_ARGS             Optional additional flags appended to vllm api_server
#   VLLM_PYTHON            Python executable (default: python3)
#   VENV_ACTIVATE          Optional virtualenv activate script
#   CONDA_SH / CONDA_ENV   Optional conda environment activation
#   RUN_DIR                Directory for server.pid, server.log, server.json
#   DRY_RUN                1 to print command & metadata without launching
#   WAIT_READY             1 to poll /v1/models until served model appears (default: 0)
#   READY_TIMEOUT          Readiness wait timeout in seconds (default: 600)
#   READY_INTERVAL         Readiness poll interval in seconds (default: 5)
#   RUN_MODE               background (default) or foreground (--foreground)
set -euo pipefail

RUN_MODE="${RUN_MODE:-background}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --foreground) RUN_MODE="foreground"; shift ;;
    --background) RUN_MODE="background"; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

: "${DEPLOY_MODEL_PATH:?Set DEPLOY_MODEL_PATH to a checkpoint directory or HuggingFace model ID}"
DEPLOY_MODEL_NAME="${DEPLOY_MODEL_NAME:-$(basename "${DEPLOY_MODEL_PATH%/}")}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
VLLM_PYTHON="${VLLM_PYTHON:-python3}"
DRY_RUN="${DRY_RUN:-0}"
WAIT_READY="${WAIT_READY:-0}"
READY_TIMEOUT="${READY_TIMEOUT:-600}"
READY_INTERVAL="${READY_INTERVAL:-5}"

if [[ -z "${TENSOR_PARALLEL_SIZE:-}" ]]; then
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra _gpus <<< "${CUDA_VISIBLE_DEVICES}"
    TENSOR_PARALLEL_SIZE="${#_gpus[@]}"
  else
    TENSOR_PARALLEL_SIZE="1"
  fi
fi

SAFE_NAME="$(printf '%s' "${DEPLOY_MODEL_NAME}" | tr -c 'A-Za-z0-9._-' '_')"
RUN_DIR="${RUN_DIR:-${TMPDIR:-/tmp}/rollout_vllm_${SAFE_NAME}_${PORT}}"
PID_FILE="${RUN_DIR}/server.pid"
LOG_FILE="${RUN_DIR}/server.log"
META_FILE="${RUN_DIR}/server.json"
API_BASE="http://${HOST}:${PORT}/v1"

CMD=(
  "${VLLM_PYTHON}" -m vllm.entrypoints.openai.api_server
  --model "${DEPLOY_MODEL_PATH}"
  --served-model-name "${DEPLOY_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
)
[[ "${TRUST_REMOTE_CODE}" == "1" ]] && CMD+=(--trust-remote-code)
[[ -n "${MAX_MODEL_LEN:-}" ]] && CMD+=(--max-model-len "${MAX_MODEL_LEN}")
[[ -n "${DTYPE:-}" ]] && CMD+=(--dtype "${DTYPE}")
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  python3 - "${DEPLOY_MODEL_NAME}" "${DEPLOY_MODEL_PATH}" "${API_BASE}" "${RUN_DIR}" "${TENSOR_PARALLEL_SIZE}" "${CMD[@]}" <<'PY'
import json, sys
print(json.dumps({
    "dry_run": True,
    "backend": "vllm",
    "model_name": sys.argv[1],
    "model_path": sys.argv[2],
    "api_base": sys.argv[3],
    "run_dir": sys.argv[4],
    "tensor_parallel_size": int(sys.argv[5]),
    "command": sys.argv[6:],
}, indent=2))
PY
  exit 0
fi

mkdir -p "${RUN_DIR}"

if [[ -f "${PID_FILE}" ]]; then
  existing_pid="$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)"
  if [[ "${existing_pid}" =~ ^[0-9]+$ ]] && kill -0 "${existing_pid}" 2>/dev/null; then
    echo "Refusing duplicate launch: vLLM PID ${existing_pid} from ${PID_FILE} is still running" >&2
    exit 2
  fi
fi

activate_env() {
  if [[ -n "${VENV_ACTIVATE:-}" ]]; then
    [[ -f "${VENV_ACTIVATE}" ]] || { echo "missing VENV_ACTIVATE: ${VENV_ACTIVATE}" >&2; exit 2; }
    # shellcheck disable=SC1090
    . "${VENV_ACTIVATE}"
  fi
  if [[ -n "${CONDA_ENV:-}" ]]; then
    if [[ -n "${CONDA_SH:-}" ]]; then
      [[ -f "${CONDA_SH}" ]] || { echo "missing CONDA_SH: ${CONDA_SH}" >&2; exit 2; }
      # shellcheck disable=SC1090
      . "${CONDA_SH}"
    elif command -v conda >/dev/null 2>&1; then
      eval "$(conda shell.bash hook)"
    else
      echo "CONDA_ENV=${CONDA_ENV} set, but conda is not in PATH and CONDA_SH is unset" >&2
      exit 2
    fi
    conda activate "${CONDA_ENV}"
  fi
}

write_meta() {
  local status="$1" pid="$2" started_at="$3"
  python3 - "${META_FILE}" "${status}" "${DEPLOY_MODEL_NAME}" "${DEPLOY_MODEL_PATH}" "${API_BASE}" "${HOST}" "${PORT}" "${TENSOR_PARALLEL_SIZE}" "${pid}" "${PID_FILE}" "${LOG_FILE}" "${started_at}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
tmp = p.with_suffix(".json.tmp")
tmp.write_text(json.dumps({
    "status": sys.argv[2],
    "backend": "vllm",
    "model_name": sys.argv[3],
    "routed_model_id": sys.argv[3],
    "model_path": sys.argv[4],
    "api_base": sys.argv[5],
    "proxy_url": sys.argv[5],
    "host": sys.argv[6],
    "port": int(sys.argv[7]),
    "tensor_parallel_size": int(sys.argv[8]),
    "pid": int(sys.argv[9]),
    "pgid": int(sys.argv[9]),
    "pid_file": sys.argv[10],
    "log_file": sys.argv[11],
    "started_at": sys.argv[12],
}, indent=2) + "\n", encoding="utf-8")
tmp.replace(p)
PY
}

STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
activate_env

if [[ "${RUN_MODE}" == "foreground" ]]; then
  printf '%s\n' "$$" > "${PID_FILE}"
  write_meta "starting" "$$" "${STARTED_AT}"
  exec "${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
fi

if command -v setsid >/dev/null 2>&1; then
  setsid "${CMD[@]}" </dev/null >>"${LOG_FILE}" 2>&1 &
else
  nohup "${CMD[@]}" </dev/null >>"${LOG_FILE}" 2>&1 &
fi
CHILD_PID=$!
printf '%s\n' "${CHILD_PID}" > "${PID_FILE}"
write_meta "starting" "${CHILD_PID}" "${STARTED_AT}"

if [[ "${WAIT_READY}" == "1" ]]; then
  deadline=$((SECONDS + READY_TIMEOUT))
  while true; do
    if ! kill -0 "${CHILD_PID}" 2>/dev/null; then
      write_meta "failed" "${CHILD_PID}" "${STARTED_AT}"
      echo "vLLM server PID ${CHILD_PID} exited before becoming ready; inspect ${LOG_FILE}" >&2
      exit 1
    fi
    if python3 - "${API_BASE}/models" "${DEPLOY_MODEL_NAME}" <<'PY' 2>/dev/null
import json, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=5) as resp:
    data = json.loads(resp.read().decode("utf-8"))
ids = {item.get("id") for item in data.get("data", []) if isinstance(item, dict)}
sys.exit(0 if sys.argv[2] in ids else 1)
PY
    then
      write_meta "ready" "${CHILD_PID}" "${STARTED_AT}"
      break
    fi
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      echo "Timed out after ${READY_TIMEOUT}s waiting for ${DEPLOY_MODEL_NAME} at ${API_BASE}/models" >&2
      exit 1
    fi
    sleep "${READY_INTERVAL}"
  done
fi

cat "${META_FILE}"

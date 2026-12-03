#!/bin/bash
# Local / multi-node bash launcher for one OSS SFT training run.
#
# Modes:
#   background (default)  Starts the training script detached in its own session
#                         (setsid), records PID/PGID to PID_FILE, redirects
#                         stdout/stderr to TRAIN_LOG_FILE, and atomically writes
#                         the final exit code to EXIT_CODE_FILE on completion.
#   foreground            Pass --foreground (or RUN_MODE=foreground) to run
#                         synchronously while tee-ing logs to TRAIN_LOG_FILE.
#
# Required environment:
#   JOB_NAME, RUN_SCRIPT, LAUNCH_ENV_FILE, LAUNCH_ARGS_FILE,
#   TRAIN_LOG_FILE, PID_FILE, EXIT_CODE_FILE
# Optional environment:
#   RUN_MODE, MASTER_ADDR, MASTER_PORT, NODE_COUNT, NODE_RANK, GPUS_PER_NODE,
#   CUDA_VISIBLE_DEVICES, VENV_ACTIVATE, CONDA_SH, CONDA_ENV
set -euo pipefail

RUN_MODE="${RUN_MODE:-background}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --foreground) RUN_MODE="foreground"; shift ;;
    --background) RUN_MODE="background"; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (expected --foreground or --background)" >&2; exit 2 ;;
  esac
done

: "${JOB_NAME:?Set a unique job name for this training run}"
: "${RUN_SCRIPT:?Set to the iteration-owned framework run script}"
: "${LAUNCH_ENV_FILE:?Set to the iteration-owned launch env file}"
: "${LAUNCH_ARGS_FILE:?Set to the iteration-owned launch args file}"
: "${TRAIN_LOG_FILE:?Set to iter_NNN/logs/train.log}"
: "${PID_FILE:?Set to iter_NNN/logs/train.pid}"
: "${EXIT_CODE_FILE:?Set to iter_NNN/logs/train.exit_code}"

for path in "${RUN_SCRIPT}" "${LAUNCH_ENV_FILE}" "${LAUNCH_ARGS_FILE}"; do
  [[ -f "${path}" ]] || { echo "missing launch-surface file: ${path}" >&2; exit 2; }
  [[ "${path}" == /* ]] || { echo "launch-surface path must be absolute: ${path}" >&2; exit 2; }
done
for path in "${TRAIN_LOG_FILE}" "${PID_FILE}" "${EXIT_CODE_FILE}"; do
  [[ "${path}" == /* ]] || { echo "log/state path must be absolute: ${path}" >&2; exit 2; }
done

mkdir -p "$(dirname "${TRAIN_LOG_FILE}")" "$(dirname "${PID_FILE}")" "$(dirname "${EXIT_CODE_FILE}")"

if [[ -f "${PID_FILE}" && ! -f "${EXIT_CODE_FILE}" ]]; then
  existing_pid="$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)"
  if [[ "${existing_pid}" =~ ^[0-9]+$ ]] && kill -0 "${existing_pid}" 2>/dev/null; then
    echo "Refusing duplicate launch: PID ${existing_pid} from ${PID_FILE} is still running" >&2
    exit 2
  fi
fi

rm -f "${EXIT_CODE_FILE}" "${EXIT_CODE_FILE}.tmp."*

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export NODE_COUNT="${NODE_COUNT:-1}"
export NODE_RANK="${NODE_RANK:-0}"
[[ -n "${MASTER_PORT:-}" ]] && export MASTER_PORT
[[ -n "${GPUS_PER_NODE:-}" ]] && export GPUS_PER_NODE
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && export CUDA_VISIBLE_DEVICES
export JOB_NAME RUN_SCRIPT LAUNCH_ENV_FILE LAUNCH_ARGS_FILE EXIT_CODE_FILE
export VENV_ACTIVATE="${VENV_ACTIVATE:-}" CONDA_SH="${CONDA_SH:-}" CONDA_ENV="${CONDA_ENV:-}"

STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

RUNNER_CMD='
set -u
write_rc() { local tmp="${EXIT_CODE_FILE}.tmp.$$"; printf "%s\n" "$1" > "${tmp}" && mv -f "${tmp}" "${EXIT_CODE_FILE}"; }
if [ -n "${VENV_ACTIVATE:-}" ]; then
  [ -f "${VENV_ACTIVATE}" ] || { echo "missing VENV_ACTIVATE: ${VENV_ACTIVATE}" >&2; write_rc 2; exit 2; }
  . "${VENV_ACTIVATE}"
fi
if [ -n "${CONDA_ENV:-}" ]; then
  if [ -n "${CONDA_SH:-}" ]; then
    [ -f "${CONDA_SH}" ] || { echo "missing CONDA_SH: ${CONDA_SH}" >&2; write_rc 2; exit 2; }
    . "${CONDA_SH}"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  else
    echo "CONDA_ENV=${CONDA_ENV} set, but conda is not in PATH and CONDA_SH is unset" >&2; write_rc 2; exit 2
  fi
  conda activate "${CONDA_ENV}" || { rc=$?; write_rc "${rc}"; exit "${rc}"; }
fi
set +e
bash "${RUN_SCRIPT}" "${LAUNCH_ENV_FILE}" "${LAUNCH_ARGS_FILE}"
rc=$?
write_rc "${rc}"
exit "${rc}"
'

if [[ "${RUN_MODE}" == "foreground" ]]; then
  printf '%s\n' "$$" > "${PID_FILE}"
  set +e
  bash -c "${RUNNER_CMD}" 2>&1 | tee -a "${TRAIN_LOG_FILE}"
  rc="${PIPESTATUS[0]}"
  set -e
  echo "job_id=${JOB_NAME}"
  echo "launcher=local_bash"
  echo "run_mode=foreground"
  echo "pid=$$"
  echo "exit_code=${rc}"
  echo "exit_code_path=${EXIT_CODE_FILE}"
  echo "train_log_path=${TRAIN_LOG_FILE}"
  echo "started_at=${STARTED_AT}"
  exit "${rc}"
fi

if command -v setsid >/dev/null 2>&1; then
  setsid bash -c "${RUNNER_CMD}" </dev/null >>"${TRAIN_LOG_FILE}" 2>&1 &
else
  nohup bash -c "${RUNNER_CMD}" </dev/null >>"${TRAIN_LOG_FILE}" 2>&1 &
fi
CHILD_PID=$!
printf '%s\n' "${CHILD_PID}" > "${PID_FILE}"

PID_START_TICKS=""
if [[ -r "/proc/${CHILD_PID}/stat" ]]; then
  PID_START_TICKS="$(python3 - "/proc/${CHILD_PID}/stat" <<'PY' 2>/dev/null || true
import sys
data = open(sys.argv[1], "r", encoding="utf-8", errors="replace").read()
end = data.rfind(")")
if end != -1:
    fields = data[end + 2:].split()
    if len(fields) > 19:
        print(fields[19])
PY
)"
fi

echo "launched ${JOB_NAME} in background (node ${NODE_RANK}/${NODE_COUNT}, master=${MASTER_ADDR})"
echo "job_id=${JOB_NAME}"
echo "launcher=local_bash"
echo "run_mode=background"
echo "pid=${CHILD_PID}"
echo "pgid=${CHILD_PID}"
[[ -n "${PID_START_TICKS}" ]] && echo "pid_start_ticks=${PID_START_TICKS}"
echo "pid_file=${PID_FILE}"
echo "exit_code_path=${EXIT_CODE_FILE}"
echo "train_log_path=${TRAIN_LOG_FILE}"
echo "started_at=${STARTED_AT}"

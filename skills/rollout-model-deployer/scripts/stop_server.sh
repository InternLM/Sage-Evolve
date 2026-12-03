#!/bin/bash
# Stop a local vLLM or SGLang inference server launched by rollout-model-deployer.
#
# Usage:
#   bash stop_server.sh --run-dir /path/to/run_dir [--timeout 30]
#   bash stop_server.sh --pid-file /path/to/server.pid [--timeout 30]
#   RUN_DIR=/path/to/run_dir bash stop_server.sh
set -euo pipefail

RUN_DIR="${RUN_DIR:-}"
PID_FILE="${PID_FILE:-}"
TIMEOUT="${TIMEOUT:-30}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --pid-file) PID_FILE="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${PID_FILE}" ]]; then
  [[ -n "${RUN_DIR}" ]] || { echo "Provide --run-dir or --pid-file" >&2; exit 2; }
  PID_FILE="${RUN_DIR}/server.pid"
fi
META_FILE="${RUN_DIR:+${RUN_DIR}/server.json}"
if [[ -z "${META_FILE}" ]]; then
  META_FILE="$(dirname "${PID_FILE}")/server.json"
fi

if [[ ! -f "${PID_FILE}" ]]; then
  echo "No PID file found at ${PID_FILE}; assuming already stopped."
  exit 0
fi

PID="$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)"
if [[ ! "${PID}" =~ ^[0-9]+$ ]]; then
  echo "Invalid PID in ${PID_FILE}: '${PID}'" >&2
  exit 2
fi

if kill -0 "${PID}" 2>/dev/null; then
  kill -TERM -- "-${PID}" 2>/dev/null || kill -TERM "${PID}" 2>/dev/null || true
  deadline=$((SECONDS + TIMEOUT))
  while kill -0 "${PID}" 2>/dev/null; do
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      echo "Process ${PID} did not exit within ${TIMEOUT}s; sending SIGKILL" >&2
      kill -KILL -- "-${PID}" 2>/dev/null || kill -KILL "${PID}" 2>/dev/null || true
      sleep 1
      break
    fi
    sleep 1
  done
fi

rm -f "${PID_FILE}"
if [[ -f "${META_FILE}" ]]; then
  python3 - "${META_FILE}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
p = Path(sys.argv[1])
try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)
if isinstance(data, dict):
    data["status"] = "stopped"
    data["stopped_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
PY
fi

echo "Stopped server PID ${PID}."

#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  printf 'error: Python interpreter not found: %s\n' "${PYTHON_BIN}" >&2
  exit 127
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/stage_preflight.py" "$@"

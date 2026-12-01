#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ( "$1" != "cpu" && "$1" != "cuda" ) ]]; then
  echo "Usage: bash benchmarks/router_trace/bootstrap.sh cpu|cuda NEW_VENV_PATH" >&2
  exit 2
fi
rt_kind="$1"
rt_env="$2"
rt_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -e "$rt_env" ]]; then
  echo "Refusing to replace existing environment: $rt_env" >&2
  exit 2
fi
python3 -m venv "$rt_env"
"$rt_env/bin/python" -m pip install -r "$rt_dir/requirements-${rt_kind}.lock"
"$rt_env/bin/python" -m pip check
echo "Environment ready: $rt_env. No model weights downloaded; no experiments started."

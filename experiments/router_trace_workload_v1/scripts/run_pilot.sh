#!/usr/bin/env bash
# Explicit operator invocation only. Never launches the full experiment matrix.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'Usage: bash run_pilot.sh PYTHON MODEL_SNAPSHOT NEW_OUTPUT_DIR' >&2
  exit 2
fi
rt_python="$1"
rt_model="$2"
rt_out="$3"
rt_workload="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$rt_workload/../.."
mkdir "$rt_out"
rt_out="$(cd "$rt_out" && pwd)"
exec > >(tee -a "$rt_out/launch.log") 2>&1
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
"$rt_python" "$rt_workload/scripts/verify_bundle.py"
"$rt_python" -m benchmarks.router_trace.cli check-env --require-cuda --out "$rt_out/environment.json"
"$rt_python" -m benchmarks.router_trace.cli check-model --model-dir "$rt_model" --out "$rt_out/model-check.json"
nvidia-smi --query-gpu=timestamp,uuid,name,memory.used,memory.total --format=csv --loop-ms=200 --filename="$rt_out/gpu-memory.csv" &
rt_monitor=$!
trap 'kill "$rt_monitor" 2>/dev/null || true' EXIT
"$rt_python" -m benchmarks.router_trace.cli run --config "$rt_workload/frozen/config/qwen_smoke.json" --prompts "$rt_workload/frozen/prompt_manifest.json" --model-dir "$rt_model" --out "$rt_out/smoke"
"$rt_python" -m benchmarks.router_trace.cli validate "$rt_out/smoke" --require-checkpoint
"$rt_python" -m benchmarks.router_trace.cli run --config "$rt_workload/frozen/config/qwen_capacity_pilot.json" --prompts "$rt_workload/frozen/prompt_manifest.json" --model-dir "$rt_model" --out "$rt_out/capacity" --measure-overhead
"$rt_python" -m benchmarks.router_trace.cli validate "$rt_out/capacity" --require-checkpoint
"$rt_python" "$rt_workload/scripts/summarize_pilot.py" "$rt_out" --out "$rt_out/pilot_summary.json"
echo 'Pilot artifacts ready for review. Full experiments require a separate explicit command.'

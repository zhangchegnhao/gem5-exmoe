#!/usr/bin/env bash
# Run only AFTER manual Pilot acceptance. Resume by repeating the same command.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'Usage: bash run_full.sh PYTHON MODEL_SNAPSHOT OUTPUT_DIR' >&2
  exit 2
fi
rt_python="$1"
rt_model="$2"
rt_out="$3"
rt_workload="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$rt_workload/../.."
mkdir -p "$rt_out"
rt_out="$(cd "$rt_out" && pwd)"
exec > >(tee -a "$rt_out/launch.log") 2>&1
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
"$rt_python" "$rt_workload/scripts/verify_bundle.py"
for rt_repeat in 0 1 2; do
  rt_resume=()
  if [[ -e "$rt_out/repeat-$rt_repeat/plan.json" ]]; then rt_resume=(--resume); fi
  "$rt_python" -m benchmarks.router_trace.cli run --config "$rt_workload/frozen/config/qwen_full.json" --prompts "$rt_workload/frozen/prompt_manifest.json" --model-dir "$rt_model" --repeat-id "$rt_repeat" --out "$rt_out/repeat-$rt_repeat" "${rt_resume[@]}"
  "$rt_python" -m benchmarks.router_trace.cli validate "$rt_out/repeat-$rt_repeat" --require-checkpoint
done

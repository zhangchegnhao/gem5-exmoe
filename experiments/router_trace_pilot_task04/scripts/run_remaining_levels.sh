#!/usr/bin/env bash
# Bounded Pilot: exactly one short and one capacity batch per size. No full matrix.
set -euo pipefail
cd /data/router-task04/workspace
py=/opt/router-trace-venv/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
"$py" -c 'import json; assert json.load(open("/data/router-task04/boundary-comparison.json"))["passed"]'
"$py" -c 'import json; assert json.load(open("/data/router-task04/results/allocator-expandable-v1/capacity-bs-016/COMPLETED.json"))["status"]=="validated"'
for batch in 32 64; do
  for stage in short capacity; do
    label=$(printf '%s-bs-%03d' "$stage" "$batch")
    "$py" experiments/router_trace_pilot_task04/scripts/run_one.py "$stage" "$batch" --allocator-expandable > "/data/router-task04/logs/allocator-expandable-v1-$label.log" 2>&1
    "$py" -m benchmarks.router_trace.cli validate "/data/router-task04/results/allocator-expandable-v1/$label" --require-checkpoint > "/data/router-task04/logs/allocator-expandable-v1-$label-revalidate.log" 2>&1
    printf 'PASSED %s\n' "$label"
  done
done

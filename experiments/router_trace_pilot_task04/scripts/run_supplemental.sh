#!/usr/bin/env bash
set -euo pipefail
cd /data/router-task04/workspace
py=/opt/router-trace-venv/bin/python
scripts=experiments/router_trace_pilot_task04/scripts
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$py" -c 'import json; assert json.load(open("/data/router-task04/results/allocator-expandable-v1/overhead-bs-064/COMPLETED.json"))["status"]=="validated"'
"$py" "$scripts/run_one.py" natural128 4 --allocator-expandable > /data/router-task04/logs/allocator-expandable-v1-natural128-bs-004.log 2>&1
printf 'PASSED actual-natural-eos\n'
"$py" /data/router-task04/prefill_sensitivity_repeatability.py \
 --model-dir /data/router-task04/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 \
 --prompts experiments/router_trace_workload_v1/frozen/prompt_manifest.json \
 --out /data/router-task04/prefill-repeatability.json --repeatability \
 > /data/router-task04/logs/prefill-repeatability.log 2>&1
printf 'PASSED same-shape-prefill-repeatability\n'

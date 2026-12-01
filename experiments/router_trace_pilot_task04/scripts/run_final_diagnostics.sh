#!/usr/bin/env bash
set -euo pipefail
cd /data/router-task04/workspace
py=/opt/router-trace-venv/bin/python
scripts=experiments/router_trace_pilot_task04/scripts
model=/data/router-task04/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9
prompts=experiments/router_trace_workload_v1/frozen/prompt_manifest.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
# Recheck lower levels in the same final allocator environment for comparable estimates.
"$py" -c 'import json; assert json.load(open("/data/router-task04/results/allocator-expandable-v1/capacity-bs-064/COMPLETED.json"))["status"]=="validated"'
for batch in 1 4 8; do
  for stage in short capacity; do
    label=$(printf '%s-bs-%03d' "$stage" "$batch")
    "$py" "$scripts/run_one.py" "$stage" "$batch" --allocator-expandable > "/data/router-task04/logs/allocator-expandable-v1-$label.log" 2>&1
    printf 'PASSED final-environment %s\n' "$label"
  done
done
"$py" -c 'import json; from pathlib import Path; [json.loads((Path("/data/router-task04/results/allocator-expandable-v1")/f"capacity-bs-{b:03d}"/"COMPLETED.json").read_text()) for b in [1,4,8,16,32,64]]'
"$py" "$scripts/eos_padding_diagnostic.py" --model-dir "$model" --prompts "$prompts" \
  --template-attempt /data/router-task04/results/short-bs-001/repeat-000/fixed_active/bs-001/b001-c000-g000/attempt-000 \
  --out /data/router-task04/results/eos-padding-diagnostic \
  > /data/router-task04/logs/eos-padding-diagnostic.log 2>&1
printf 'PASSED eos-padding-diagnostic\n'
"$py" "$scripts/prefill_sensitivity.py" --model-dir "$model" --prompts "$prompts" \
  --out /data/router-task04/prefill-sensitivity.json \
  > /data/router-task04/logs/prefill-sensitivity.log 2>&1
printf 'COMPLETED prefill-sensitivity\n'
for batch in 1 64; do
  label=$(printf 'overhead-bs-%03d' "$batch")
  "$py" "$scripts/run_one.py" overhead "$batch" --allocator-expandable > "/data/router-task04/logs/allocator-expandable-v1-$label.log" 2>&1
  printf 'PASSED %s\n' "$label"
done
"$py" "$scripts/report_measurements.py" /data/router-task04/results/allocator-expandable-v1 --out /data/router-task04/pilot-measurements.json

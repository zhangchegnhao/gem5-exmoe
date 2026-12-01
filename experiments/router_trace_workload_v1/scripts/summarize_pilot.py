"""Summarize actual Pilot records, never invent hardware measurements."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.router_trace.common import read_json, write_json, require
from benchmarks.router_trace.artifacts import validate_batch


def summarize(root):
    require(read_json(root/"smoke/pilot_equivalence.json")["passed"], "smoke equivalence missing/failed")
    done = read_json(root/"capacity/COMPLETED.json")
    rows = []
    for relative in done["batches"]:
        p = root/"capacity"/relative
        validate_batch(p, require_checkpoint=True)
        m = read_json(p/"manifest.json")
        overhead = read_json(p/"overhead.json")
        require(overhead["passed"], "overhead token equivalence failed")
        require(m["memory"] is not None, "hardware measurement missing")
        # Summed measured phases exclude checkpoint load and final matrix revalidation.
        measured = m["decode_and_capture_wall_ns"] + m["artifact_write_wall_ns"] + m["aggregation_validation_wall_ns"]
        rows.append(dict(batch_size=m["initial_batch_size"], memory=m["memory"], timings=m["timings"],
                         artifact_write_wall_ns=m["artifact_write_wall_ns"],
                         aggregation_validation_wall_ns=m["aggregation_validation_wall_ns"],
                         measured_batch_phases_ns=measured,
                         median_relative_trace_overhead=overhead["median_relative_wall_overhead"],
                         oom=False, router_validation_passed=True))
    require(sorted(r["batch_size"] for r in rows) == [1,4,8,16,32,64], "capacity matrix incomplete")
    seconds = 3*sum((256//r["batch_size"])*r["measured_batch_phases_ns"]/1e9 for r in rows)
    return dict(status="pilot_completed_pending_manual_acceptance", measurements=rows,
                estimated_three_repeat_measured_phases_gpu_hours=seconds/3600,
                estimate_scope="one measured batch per BS extrapolated; add 3 checkpoint loads, final validation, transfer, startup, contingency; not billed hours",
                driver_peak_scope="gpu-memory.csv samples every 200ms, sampled lower bound; torch allocator peaks recorded separately",
                full_run_authorized=False)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require(not a.out.exists(), "output exists")
    write_json(a.out, summarize(a.pilot))

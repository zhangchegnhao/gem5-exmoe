#!/usr/bin/env python3
"""Export ONLY complete, validated CUDA runs. CPU checks/plans are not timings."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from common import digest, summarize, write_json


def read_verified_run(run: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((run/"manifest.json").read_text())
    if (manifest.get("schema_version") != 1 or manifest.get("status") != "completed"
            or manifest.get("mode") != "cuda" or manifest.get("measurement_origin") != "cuda_events_real_device"):
        raise ValueError("Only a complete real CUDA run can be exported; plans/CPU checks/partial runs are rejected")
    config = json.loads((run/"config.json").read_text())
    if digest(config) != manifest["config_sha256"]:
        raise ValueError("config hash mismatch")
    cases = json.loads((run/"plan.json").read_text())["cases"]
    expected = {case["id"]: case for case in cases}
    if len(expected) != len(cases) or len(cases) != manifest["case_count"]:
        raise ValueError("invalid plan case count")
    records = [json.loads(line) for line in (run/"cases.jsonl").read_text().splitlines() if line.strip()]
    seen = set()
    for record in records:
        case = record["case"]
        if case["id"] in seen or case != expected.get(case["id"]):
            raise ValueError("duplicate or mismatched case")
        seen.add(case["id"])
        if record.get("schema_version") != 1 or record.get("mode") != "cuda" or record["validation"].get("passed") is not True:
            raise ValueError("unvalidated or non-CUDA record")
        samples = record["timing"]["samples"]
        if len(samples) != config["measurement"]["samples"]:
            raise ValueError("wrong sample count")
        for index, sample in enumerate(samples):
            calls = sample["calls"]
            if calls != config["measurement"]["inner_iterations"] or sample["index"] != index:
                raise ValueError("wrong sample order or repetition count")
            for clock in ("cuda", "wall"):
                batch, mean = sample[f"{clock}_batch_us"], sample[f"{clock}_mean_us"]
                if not math.isfinite(batch) or batch <= 0 or not math.isclose(batch/calls, mean, rel_tol=1e-9):
                    raise ValueError("invalid timing units or batch-mean mismatch")
        for clock in ("cuda", "wall"):
            actual = summarize([sample[f"{clock}_mean_us"] for sample in samples])
            if actual != record["timing"][clock]:
                raise ValueError("summary does not match raw samples")
    if seen != set(expected):
        raise ValueError("missing cases; partial runs cannot be exported")
    return manifest, records


def export(run: Path, output: Path) -> None:
    manifest, records = read_verified_run(run)
    output.mkdir(parents=True, exist_ok=False)
    fields = ["case_id", "suite", "kind", "dtype", "shape_json", "gpu_name", "implementation",
              "cuda_median_us", "cuda_p05_us", "cuda_p95_us", "cuda_stdev_us", "wall_median_us",
              "logical_io_bytes", "matmul_flops", "matmul_equivalent_tflops", "flops_scope", "samples", "calls_per_sample"]
    with (output/"summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            case, timing = record["case"], record["timing"]
            flops = case["matmul_flops"]
            writer.writerow({
                "case_id": case["id"], "suite": case["suite"], "kind": case["kind"], "dtype": case["dtype"],
                "shape_json": json.dumps(case["params"], sort_keys=True), "gpu_name": manifest["gpu"]["name"],
                "implementation": record["implementation"], "cuda_median_us": timing["cuda"]["median_us"],
                "cuda_p05_us": timing["cuda"]["p05_us"], "cuda_p95_us": timing["cuda"]["p95_us"],
                "cuda_stdev_us": timing["cuda"]["stdev_us"], "wall_median_us": timing["wall"]["median_us"],
                "logical_io_bytes": case["logical_io_bytes"], "matmul_flops": flops,
                "matmul_equivalent_tflops": flops/timing["cuda"]["median_us"]/1e6 if flops else None,
                "flops_scope": case["flops_scope"], "samples": timing["cuda"]["sample_count"],
                "calls_per_sample": timing["samples"][0]["calls"]})
    write_json(output/"latency_table.json", {
        "schema_version": 1, "source_manifest": manifest, "time_unit": "us",
        "scope": "whole eager operator measured on the named GPU; includes that GPU's memory effects",
        "integration_warning": "NOT compute-only. Do not add this latency to Ramulator memory latency. No interpolation or simulator adapter is implemented.",
        "percentile_scope": "batch-mean sample distribution, not single-call tail latency",
        "entries": [{"case": r["case"], "implementation": r["implementation"],
                     "metadata": r["metadata"], "cuda": r["timing"]["cuda"], "wall": r["timing"]["wall"]} for r in records]})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="new directory, default: RUN/derived")
    args = parser.parse_args()
    try:
        output = args.out or args.run/"derived"
        export(args.run, output)
        print(f"Validated export -> {output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Export rejected: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

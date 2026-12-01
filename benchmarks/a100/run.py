#!/usr/bin/env python3
"""Plan on any machine; validate on CPU; collect real timings only with CUDA."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shlex
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from collect_env import collect_environment
from common import digest, expand_cases, load_config, summarize, write_json


def measure_cuda(operation, measurement: dict, torch) -> dict:
    """Percentiles describe batch-mean sample durations, not single-call tail latency."""
    for _ in range(measurement["warmup"]):
        operation()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Initialize the events outside the measured wall interval.
    start.record()
    end.record()
    end.synchronize()
    inner = measurement["inner_iterations"]
    samples = []
    for index in range(measurement["samples"]):
        wall_start = time.perf_counter_ns()
        start.record()
        for _ in range(inner):
            operation()
        end.record()
        end.synchronize()
        wall_us = (time.perf_counter_ns()-wall_start)/1000
        cuda_us = start.elapsed_time(end)*1000
        samples.append({"index": index, "calls": inner, "cuda_batch_us": cuda_us,
                        "cuda_mean_us": cuda_us/inner, "wall_batch_us": wall_us,
                        "wall_mean_us": wall_us/inner})
    return {"samples": samples,
            "cuda": summarize([s["cuda_mean_us"] for s in samples]),
            "wall": summarize([s["wall_mean_us"] for s in samples]),
            "timing_scope": "CUDA-event elapsed on current stream over eager repeated calls; may include host submission gaps; wall includes event submission and final synchronization",
            "percentile_scope": "distribution of batch means, not individual-call p95",
            "cache_policy": "same input tensors reused; warm cache allowed; no cache flush",
            "allocation_policy": "inputs prepared outside ROI; operator output/intermediate allocations inside ROI; PyTorch caching allocator"}


def snapshot_sources(out: Path) -> dict:
    root = Path(__file__).resolve().parent
    sources = out / "sources"
    sources.mkdir()
    hashes = {}
    for pattern in ("*.py", "*.md", "requirements.txt"):
        for path in sorted(root.glob(pattern)):
            contents = path.read_bytes()
            (sources/path.name).write_bytes(contents)
            hashes[path.name] = hashlib.sha256(contents).hexdigest()
    return hashes


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="NEW directory; never overwrite a run")
    parser.add_argument("--mode", choices=("plan", "cpu-check", "cuda"), default="plan")
    parser.add_argument("--device", type=int, default=0, help="logical CUDA device after CUDA_VISIBLE_DEVICES")
    parser.add_argument("--case", default="*", help="glob matched against suite name or case ID")
    parser.add_argument("--allow-non-a100", action="store_true", help="explicitly label non-A100 CUDA measurements")
    parser.add_argument("--nvtx", action="store_true", help="mark each measurement phase for Nsight; profile in a separate run")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        cases = [c for c in expand_cases(config) if fnmatch.fnmatchcase(c["id"], args.case) or fnmatch.fnmatchcase(c["suite"], args.case)]
        if not cases:
            raise ValueError("--case matched no cases")
        if args.device < 0:
            raise ValueError("device must be nonnegative")
        if args.mode == "cpu-check" and any(c["estimated_peak_bytes"] > 128*1024**2 for c in cases):
            raise ValueError("cpu-check is for tiny correctness cases; use configs/smoke.json")
        # Parents may already exist. The run itself MUST be new, including in plan mode.
        args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Cannot start: {exc}", file=sys.stderr)
        return 2
    manifest = {"schema_version": 1, "mode": args.mode, "status": "running", "case_count": len(cases),
                "measurement_origin": "not_measured", "config_sha256": digest(config),
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "command": shlex.join([sys.executable, *sys.argv]), "argv": [sys.executable, *sys.argv],
                "cwd": str(Path.cwd()), "case_filter": args.case, "allow_non_a100": args.allow_non_a100,
                "nvtx": args.nvtx, "notes": "synthetic operator microbenchmarks, not model execution or instruction traces"}
    current_case = None
    try:
        write_json(args.out/"manifest.json", manifest)
        manifest["source_sha256"] = snapshot_sources(args.out)
        write_json(args.out/"config.json", config)
        write_json(args.out/"plan.json", {"schema_version": 1, "cases": cases})
        write_json(args.out/"environment_before.json", collect_environment())
        if args.mode == "plan":
            manifest["status"] = "planned"
            print(f"Plan only: {len(cases)} cases -> {args.out}; no timings collected")
            return 0
        import torch
        from operators import build_operator, validate_operator

        version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
        if version < (2, 5):
            raise RuntimeError("Requires PyTorch >= 2.5 (target pin: 2.5.1)")
        if args.mode == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable: install the CUDA PyTorch wheel and verify the NVIDIA driver")
            torch.cuda.set_device(args.device)
            device = torch.device("cuda", args.device)
            props = torch.cuda.get_device_properties(device)
            is_a100 = "A100" in props.name.upper()
            if not is_a100 and not args.allow_non_a100:
                raise RuntimeError(f"Expected A100, found {props.name}; use --allow-non-a100 only for explicitly labelled comparison")
            if config["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("Selected GPU does not support bfloat16")
            manifest["gpu"] = {"name": props.name, "logical_device": args.device, "is_a100": is_a100,
                               "total_memory_bytes": props.total_memory, "sm_count": props.multi_processor_count,
                               "compute_capability": [props.major, props.minor], "properties": str(props),
                               "uuid": str(getattr(props, "uuid", "unavailable; consult nvidia-smi snapshot")),
                               "mig_name_hint": "MIG" in props.name.upper()}
            manifest["measurement_origin"] = "cuda_events_real_device"
        else:
            device = torch.device("cpu")
            torch.set_num_threads(1)
            manifest["measurement_origin"] = "cpu_correctness_only_no_timings"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        manifest["runtime"] = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                               "cudnn": torch.backends.cudnn.version(), "device": str(device),
                               "torch_build": torch.__config__.show(), "tf32": False,
                               "reduced_precision_reduction": False, "autograd": False, "torch_compile": False,
                               "attention_backend": config["attention_backend"] if args.mode == "cuda" else "math (CPU correctness only)"}
        write_json(args.out/"manifest.json", manifest)
        with (args.out/"cases.jsonl").open("x") as results, torch.inference_mode():
            for case in cases:
                current_case = case["id"]
                print(f"[{args.mode}] {current_case}", flush=True)
                if args.mode == "cuda":
                    torch.cuda.empty_cache()
                    free, _ = torch.cuda.mem_get_info(device)
                    if case["estimated_peak_bytes"] > free*config["measurement"]["max_memory_fraction"]:
                        raise RuntimeError(f"{current_case}: conservative memory estimate exceeds configured free-memory budget")
                operator = build_operator(case, device, config["attention_backend"] if args.mode == "cuda" else "math")
                record = {"schema_version": 1, "case": case, "mode": args.mode,
                          "implementation": operator.implementation, "metadata": operator.metadata,
                          "validation": validate_operator(operator, config["dtype"])}
                if args.mode == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                    if args.nvtx:
                        torch.cuda.nvtx.range_push(f"measure/{current_case}")
                    try:
                        record["timing"] = measure_cuda(operator.run, config["measurement"], torch)
                    finally:
                        if args.nvtx:
                            torch.cuda.nvtx.range_pop()
                    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                results.write(json.dumps(record, allow_nan=False) + "\n")
                results.flush()
                del operator
        manifest["status"] = "completed" if args.mode == "cuda" else "correctness_passed"
        print(f"{manifest['status']}: {len(cases)} cases -> {args.out}")
        return 0
    except Exception as exc:
        manifest.update(status="failed", failed_case=current_case, error=f"{type(exc).__name__}: {exc}")
        (args.out/"error.log").write_text(traceback.format_exc())
        print(f"Failed: {exc}; evidence retained in {args.out}", file=sys.stderr)
        return 1
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.out/"environment_after.json", collect_environment())
        write_json(args.out/"manifest.json", manifest)


if __name__ == "__main__":
    raise SystemExit(main())

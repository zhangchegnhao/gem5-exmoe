"""Versioned benchmark plans and statistics; no torch/CUDA dependency."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
AXES = {
    "gemm": ("m",), "attention": ("batch", "context"),
    "expert": ("tokens",), "router": ("tokens",),
    "dispatch": ("tokens", "routing"), "combine": ("tokens", "routing"),
}
DIMENSIONS = {
    "gemm": ("m", "n", "k"),
    "attention": ("batch", "context", "q_heads", "kv_heads", "head_dim"),
    "expert": ("tokens", "hidden", "intermediate"),
    "router": ("tokens", "hidden", "experts", "top_k"),
    "dispatch": ("tokens", "hidden", "experts", "top_k"),
    "combine": ("tokens", "hidden", "experts", "top_k"),
}


def positive_int(value: Any, field: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Atomic update inside a run directory owned by this invocation."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    allowed = {"schema_version", "description", "seed", "dtype", "attention_backend", "measurement", "suites"}
    if set(config) != allowed or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"config requires exactly {sorted(allowed)} and schema_version=1")
    if not isinstance(config["description"], str) or not config["description"].strip():
        raise ValueError("description must identify the workload provenance")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be a uint32")
    if config["dtype"] not in ("float16", "bfloat16"):
        raise ValueError("dtype must be float16 or bfloat16")
    if config["attention_backend"] not in ("flash", "math"):
        raise ValueError("attention_backend must be flash or math; no silent CUDA fallback")
    measurement = config["measurement"]
    if set(measurement) != {"warmup", "samples", "inner_iterations", "max_memory_fraction"}:
        raise ValueError("invalid measurement fields")
    for name in ("warmup", "samples", "inner_iterations"):
        positive_int(measurement[name], name)
    fraction = measurement["max_memory_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 0.9:
        raise ValueError("max_memory_fraction must be in (0, 0.9]")
    expand_cases(config)
    return config


def expand_cases(config: dict) -> list[dict]:
    if not isinstance(config["suites"], list) or not config["suites"]:
        raise ValueError("suites must be a nonempty list")
    cases, names = [], set()
    for suite in config["suites"]:
        kind = suite.get("kind")
        if kind not in AXES:
            raise ValueError(f"unknown suite kind {kind}")
        name = suite.get("name")
        if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
            raise ValueError("suite name must contain lowercase letters, digits, '-' or '_'")
        if name in names:
            raise ValueError(f"duplicate suite name {name}")
        names.add(name)
        expected = {"kind", "name", *DIMENSIONS[kind]}
        if kind in ("dispatch", "combine"):
            expected.add("routing")
        if set(suite) != expected:
            raise ValueError(f"{name}: expected exactly {sorted(expected)}")
        axes = AXES[kind]
        for axis in axes:
            values = suite[axis]
            if not isinstance(values, list) or not values or len({canonical(x) for x in values}) != len(values):
                raise ValueError(f"{name}.{axis}: expected nonempty unique list")
        for values in itertools.product(*(suite[a] for a in axes)):
            params = {k: v for k, v in suite.items() if k not in ("kind", "name")}
            params.update(zip(axes, values))
            for field in DIMENSIONS[kind]:
                positive_int(params[field], f"{name}.{field}")
            if kind == "attention" and params["q_heads"] % params["kv_heads"]:
                raise ValueError("q_heads must be divisible by kv_heads")
            if "top_k" in params and params["top_k"] > params["experts"]:
                raise ValueError("top_k exceeds experts")
            if "routing" in params and params["routing"] not in ("balanced", "skewed"):
                raise ValueError("routing must be balanced or skewed")
            case = {"kind": kind, "suite": name, "params": params, "dtype": config["dtype"]}
            case["id"] = f"{name}-{digest(case)[:12]}"
            case["seed"] = (config["seed"] + int(digest(case)[:8], 16)) % 2**32
            case.update(describe_work(case))
            cases.append(case)
    return cases


def describe_work(case: dict) -> dict:
    """Logical tensor footprints, NOT memory-controller traffic or resident bytes."""
    p, kind = case["params"], case["kind"]
    flops = None
    if kind == "gemm":
        m, n, k = (p[x] for x in ("m", "n", "k"))
        logical = 2 * (m*k + k*n + m*n)
        flops, scope = 2*m*n*k, "matmul_only; FMA=2 FLOPs"
    elif kind == "attention":
        b, s, h, kv, d = (p[x] for x in ("batch", "context", "q_heads", "kv_heads", "head_dim"))
        logical = 2 * (2*b*h*d + 2*b*kv*s*d)
        flops, scope = 4*b*h*s*d, "QK_and_PV_only; excludes softmax; query_length=1"
    elif kind == "expert":
        t, h, i = (p[x] for x in ("tokens", "hidden", "intermediate"))
        logical = 2 * (2*t*h + 3*h*i)
        flops, scope = 6*t*h*i, "three_SwiGLU_matmuls_only; excludes activation"
    elif kind == "router":
        t, h, e, k = (p[x] for x in ("tokens", "hidden", "experts", "top_k"))
        logical = 2*(t*h + h*e) + t*k*(4 + 8)
        flops, scope = 2*t*h*e, "router_projection_only; excludes softmax_topk_normalization"
    elif kind == "dispatch":
        t, h, k = (p[x] for x in ("tokens", "hidden", "top_k"))
        logical, scope = 2*t*h + 8*t*k + (2*h+8)*t*k, "not_applicable"
    else:
        t, h, k = (p[x] for x in ("tokens", "hidden", "top_k"))
        logical, scope = (2*h + 8 + 4)*t*k + 2*t*h, "not_applicable"
    # Validation uses FP32 references; math attention expands GQA and materializes scores.
    estimate = 16*logical + 64*1024**2
    if kind == "attention":
        estimate += 16*b*h*s*d + 16*b*h*s
    return {"logical_io_bytes": logical, "matmul_flops": flops, "flops_scope": scope,
            "estimated_peak_bytes": estimate,
            "bytes_scope": "sum of logical input/output tensor sizes once; excludes temporaries, caches, physical HBM traffic"}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered)-1)*q
    low = int(index)
    return ordered[low] + (ordered[min(low+1, len(ordered)-1)]-ordered[low])*(index-low)


def summarize(values: list[float]) -> dict:
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("timing samples must be finite and positive")
    return {"sample_count": len(values), "median_us": statistics.median(values),
            "p05_us": percentile(values, .05), "p95_us": percentile(values, .95),
            "min_us": min(values), "max_us": max(values),
            "mean_us": statistics.mean(values), "stdev_us": statistics.pstdev(values)}

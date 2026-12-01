"""Optional on-server original-vs-instrumented numerical equivalence gate."""
from __future__ import annotations

import torch
import time
import statistics

from .adapter import Adapter
from .collector import Collector
from .common import require
from .decode import run_decode


def verify_equivalence(model, prompts, options, output_dir=None) -> dict:
    """Exact original local-variable/dispatch reference vs Collector+Adapter.

    Diagnostic witnesses exist on both sides; the production Collector/Adapter
    is absent from the original forward. No TopK is recomputed. Not a timing run.
    """
    from .reference import observe_original, ReferenceObserver
    from .adapter import inventory
    from .common import digest, write_json

    records = []
    for enabled in (False, True):
        collector = Collector(True, audit=True) if enabled else ReferenceObserver()
        tensors, logits, handles = {}, [], []
        def save_tensor(kind, layer, expert):
            def save(module, args, output=None):
                if collector.context is not None:
                    value = args[0] if kind == "expert_input" else output[0]
                    key = (kind, collector.context.step, layer, expert)
                    require(key not in tensors, "duplicate diagnostic witness")
                    tensors[key] = value.detach().clone()
            return save
        handles.append(model.register_forward_hook(lambda module, args, output: logits.append(output.logits.detach().cpu().clone())))
        for layer in inventory(model):
            lid = layer["layer_id"]
            block = model.model.layers[lid].mlp
            handles.append(block.register_forward_hook(save_tensor("dispatch_output", lid, -1)))
            for eid, expert in enumerate(block.experts):
                handles.append(expert.register_forward_pre_hook(save_tensor("expert_input", lid, eid)))
        try:
            with Adapter(model, collector) if enabled else observe_original(model, collector):
                result = run_decode(model, prompts, collector, options)
        finally:
            for h in handles:
                h.remove()
        records.append((result, tensors, logits))
    (baseline, before, original_logits), (traced, after, observed_logits) = records
    if output_dir is not None:
        for label, result in (("original", baseline), ("traced", traced)):
            write_json(output_dir/f"equivalence-{label}.json",
                       dict(reference="diagnostic only; not performance data", **{k: result[k] for k in ("raw", "shared", "witness", "tokens", "requests")}))
    require(len(original_logits) == len(observed_logits), "adapter changed forward count")
    max_abs = 0.0
    for i, (original, observed) in enumerate(zip(original_logits, observed_logits)):
        max_abs = max(max_abs, float((original.float()-observed.float()).abs().max()))
        require(torch.equal(original, observed), f"adapter changed logits at forward {i+1}; inspect kernel determinism")
    require(before.keys() == after.keys(), "dispatch/expert witness coverage changed")
    for key in before:
        require(torch.equal(before[key], after[key]), f"adapter changed actual expert input/dispatch output: {key}")
    for name in ("raw", "shared", "witness", "tokens", "requests"):
        require(baseline[name] == traced[name], f"adapter changed {name}")
    return dict(passed=True, comparison="exact logits, actual router indices/weights, dispatch mapping/output and expert input tensors/counts",
                tolerance=dict(atol=0, rtol=0, indices="exact", dispatch="exact"), logits_max_abs_error=max_abs,
                forwards=len(original_logits), audited_raw_rows=len(traced["raw"]),
                compared_expert_input_tensors=sum(k[0] == "expert_input" for k in before),
                compared_dispatch_outputs=sum(k[0] == "dispatch_output" for k in before),
                original_route_sha256=digest(baseline["raw"]), traced_route_sha256=digest(traced["raw"]),
                original_witness_sha256=digest(baseline["witness"]), traced_witness_sha256=digest(traced["witness"]),
                reference="unmodified upstream forward; Python locals + independent diagnostic hooks; production Adapter absent",
                checkpoint_validation="caller must label model provenance")


def measure_overhead(model, prompts, options, pairs: int = 3) -> dict:
    """Paired original-forward vs trace-on measurements; no disk writes here.

    One warm-up pair is discarded. Alternating order limits thermal/order bias.
    Normal CLI execution subsequently measures actual Parquet/NPZ write time.
    """
    require(pairs >= 1, "at least one measured pair required")
    device = next(model.parameters()).device
    rows = []
    for pair in range(pairs+1):
        results = {}
        for enabled in ([False, True] if pair % 2 == 0 else [True, False]):
            collector = Collector(enabled=enabled, audit=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter_ns()
            if enabled:
                with Adapter(model, collector):
                    result = run_decode(model, prompts, collector, options)
            else:
                result = run_decode(model, prompts, collector, options)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter_ns()-start
            results[enabled] = dict(generated=[r["generated_token_ids"] for r in result["requests"]],
                                    wall_ns=elapsed, timings=result["timings"],
                                    peak_allocated_bytes=max([torch.cuda.max_memory_allocated(device)]+[v["peak_allocated_bytes"] for v in result["memory_phases"].values()]) if device.type == "cuda" else None,
                                    peak_reserved_bytes=max([torch.cuda.max_memory_reserved(device)]+[v["peak_reserved_bytes"] for v in result["memory_phases"].values()]) if device.type == "cuda" else None,
                                    memory_phases=result["memory_phases"])
            del result, collector
        require(results[False]["generated"] == results[True]["generated"], "trace overhead pair changed generated tokens")
        if pair:
            for value in results.values():
                del value["generated"]
            rows.append(dict(pair=pair, off=results[False], on=results[True],
                             relative_wall_overhead=results[True]["wall_ns"]/results[False]["wall_ns"]-1))
    return dict(passed=True, measured_pairs=pairs, discarded_warmup_pairs=1, records=rows,
                median_relative_wall_overhead=statistics.median(r["relative_wall_overhead"] for r in rows),
                scope="includes adapter setup, forward, sampling and trace materialization; excludes artifact writer; no GPU throughput claim")

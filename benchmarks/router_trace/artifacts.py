"""Typed Parquet, zero-preserving aggregation, independent validation and commits."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import SCHEMA_VERSION, require, sha256, read_json, write_json

IDENTITY = ["experiment_id", "repeat_id", "mode", "batch_id"]
BASE = [("experiment_id", pa.string()), ("repeat_id", pa.uint16()),
        ("mode", pa.string()), ("batch_id", pa.string())]
ROUTE = [("decode_step", pa.uint32()), ("layer_id", pa.uint16()), ("request_id", pa.string()),
         ("token_id", pa.uint32()), ("token_position", pa.uint32()), ("active_batch_size", pa.uint32()),
         ("terminal_probe", pa.bool_()), ("after_eos", pa.bool_()), ("forward_id", pa.uint64()),
         ("expert_kind", pa.string()), ("expert_id", pa.uint16()), ("route_slot", pa.uint8()),
         ("routing_weight", pa.float32())]
LOAD = [("decode_step", pa.uint32()), ("layer_id", pa.uint16()), ("moe_layer_index", pa.uint16()),
        ("expert_kind", pa.string()), ("expert_id", pa.uint16()), ("token_load", pa.uint32()),
        ("active_batch_size", pa.uint32()), ("terminal_probe", pa.bool_())]
FIELDS = {
    "raw": ROUTE, "shared": ROUTE,
    "aggregate": LOAD, "shared_load": LOAD,
    "steps": [("decode_step", pa.uint32()), ("forward_id", pa.uint64()), ("phase", pa.string()),
              ("input_seq_len", pa.uint32()), ("initial_batch_size", pa.uint32()),
              ("active_batch_size", pa.uint32()), ("active_request_ids", pa.list_(pa.field("element", pa.string()))),
              ("terminal_probe", pa.bool_()), ("cache_length_before", pa.uint32()),
              ("cache_length_after", pa.uint32()), ("forward_wall_time_ns", pa.uint64())],
    "tokens": [("request_id", pa.string()), ("decode_step", pa.uint32()), ("input_token_id", pa.uint32()),
               ("token_position", pa.uint32()), ("output_token_id", pa.uint32()),
               ("terminal_probe", pa.bool_()), ("is_eos_output", pa.bool_()), ("after_eos", pa.bool_())],
    "requests": [("request_id", pa.string()), ("prompt_id", pa.string()), ("source", pa.string()),
                 ("prompt_length", pa.uint32()), ("initial_batch_size", pa.uint32()),
                 ("prefill_first_output_token_id", pa.uint32()), ("generated_token_ids", pa.list_(pa.field("element", pa.uint32()))),
                 ("generated_token_count", pa.uint32()), ("first_eos_position", pa.uint32()),
                 ("decode_forward_count", pa.uint32()), ("stop_reason", pa.string())],
    "witness": [("decode_step", pa.uint32()), ("layer_id", pa.uint16()), ("request_id", pa.string()),
                ("route_slot", pa.uint8()), ("expert_id", pa.uint16()), ("expert_input_rows", pa.uint32())],
}
PATHS = {"raw": "traces/raw_routes/part-00000.parquet", "shared": "traces/raw_shared/part-00000.parquet",
         "steps": "traces/steps.parquet", "tokens": "traces/tokens.parquet", "requests": "traces/requests.parquet",
         "witness": "validation/dispatch_witness.parquet", "aggregate": "stats/expert_load.parquet",
         "shared_load": "stats/shared_load.parquet"}


def schema(name: str):
    nullable = {"routing_weight", "route_slot", "output_token_id", "first_eos_position"}
    return pa.schema([pa.field(n, t, nullable=n in nullable) for n, t in BASE + FIELDS[name]],
                     metadata={b"schema_version": SCHEMA_VERSION.encode()})


def identify(data: dict, manifest: dict):
    identity = {k: manifest[k] for k in IDENTITY}
    for name in FIELDS:
        for row in data.get(name, []):
            row.update(identity)


def aggregate(data: dict, manifest: dict) -> tuple[list[dict], list[dict]]:
    counts = Counter((r["decode_step"], r["layer_id"], r["expert_id"]) for r in data["raw"])
    shared = Counter((r["decode_step"], r["layer_id"]) for r in data["shared"])
    result, shared_result = [], []
    for step in data["steps"]:
        t = step["decode_step"]
        for layer in manifest["inventory"]:
            lid = layer["layer_id"]
            common = {k: manifest[k] for k in IDENTITY}
            common.update(decode_step=t, layer_id=lid, moe_layer_index=layer["moe_layer_index"],
                          active_batch_size=step["active_batch_size"], terminal_probe=step["terminal_probe"])
            for e in range(layer["num_experts"]):
                result.append(dict(common, expert_kind="routed", expert_id=e, token_load=counts[t, lid, e]))
            shared_result.append(dict(common, expert_kind="shared", expert_id=0, token_load=shared[t, lid]))
    return result, shared_result


def tensor_from_aggregate(rows: list[dict], steps: list[dict], manifest: dict) -> dict:
    inv = manifest["inventory"]
    require(len({x["num_experts"] for x in inv}) == 1, "NPZ v1 requires homogeneous E")
    load_dtype = manifest.get("load_tensor_dtype", "uint32")  # historical artifacts remain readable
    require(load_dtype in ("uint8", "uint32"), "unsupported load tensor dtype")
    result = np.zeros((len(steps), len(inv), inv[0]["num_experts"]), dtype=load_dtype)
    tids = [s["decode_step"] for s in steps]
    layer_indices = {x["layer_id"]: x["moe_layer_index"] for x in inv}
    seen = set()
    for row in rows:
        require(type(row["token_load"]) is int and 0 <= row["token_load"] <= row["active_batch_size"]
                and row["token_load"] <= np.iinfo(result.dtype).max, "load would overflow or exceed active B")
        index = (tids.index(row["decode_step"]), layer_indices[row["layer_id"]], row["expert_id"])
        require(index not in seen, "duplicate aggregate tensor cell")
        seen.add(index)
        result[index] = row["token_load"]
    require(len(seen) == result.size, "missing zero/nonzero tensor cells")
    return dict(load=result, decode_steps=np.asarray(tids, dtype=np.uint32),
                layer_ids=np.asarray([x["layer_id"] for x in inv], dtype=np.uint16),
                expert_ids=np.arange(inv[0]["num_experts"], dtype=np.uint16),
                active_batch_sizes=np.asarray([s["active_batch_size"] for s in steps], dtype=np.uint32),
                terminal_probe=np.asarray([s["terminal_probe"] for s in steps], dtype=np.bool_),
                **{k: np.asarray(manifest[k]) for k in IDENTITY}, schema_version=np.asarray(SCHEMA_VERSION))


def unique(rows: list[dict], fields: tuple[str, ...]) -> dict:
    mapping = {tuple(r[k] for k in fields): r for r in rows}
    require(len(mapping) == len(rows), f"duplicate primary key {fields}")
    return mapping


def validate_data(data: dict, m: dict) -> dict:
    if "forward_types" in m:
        expected_types = [dict(forward_id=i+1, forward_type="prefill")
                          for i in range(data["prefill"]["forward_count"])]
        expected_types += [dict(forward_id=s["forward_id"], decode_step=s["decode_step"],
                                forward_type="terminal_probe" if s["terminal_probe"] else "normal_decode")
                           for s in data["steps"]]
        require(m["forward_types"] == expected_types, "forward type metadata disagrees with actual steps")
    require(m["schema_version"] == SCHEMA_VERSION, "schema version mismatch")
    require(m["route_origin"] == "actual_dispatch", "only actual dispatch is supported")
    require(m["model_origin"] in ("synthetic_random_qwen", "qwen_checkpoint"), "unknown model provenance")
    inv = m["inventory"]
    require(bool(inv) and [i["moe_layer_index"] for i in inv] == list(range(len(inv))), "bad layer index map")
    layers = {i["layer_id"]: i for i in inv}
    require(len(layers) == len(inv) and all(0 < x["top_k"] <= x["num_experts"] and x["shared_experts"] == 1
                                         for x in inv), "invalid expert inventory")
    if m["model_origin"] == "qwen_checkpoint":
        require(list(layers) == list(range(24)) and all(x["num_experts"] == 60 and x["top_k"] == 4
                and not x["norm_topk_prob"] for x in inv), "official 24/60/4 inventory mismatch")
    for name in FIELDS:
        for r in data[name]:
            require(all(r[k] == m[k] for k in IDENTITY), "cross-batch/repeat identity contamination")
    o = m["decode_options"]
    require(o["mode"] == m["mode"], "mode disagreement")
    eos = set(o["eos_ids"])
    requests = unique(data["requests"], ("request_id",))
    require(len(requests) == m["initial_batch_size"] > 0, "request coverage mismatch")
    expected_counts = {}
    for (rid,), r in requests.items():
        g = r["generated_token_ids"]
        require(g and len(g) <= o["output_tokens"] and all(0 <= t < m["vocab_size"] for t in g), "invalid generated tokens")
        first = next((i+1 for i, t in enumerate(g) if t in eos), None)
        ended = o["mode"] == "natural_eos" and first is not None
        require(r["first_eos_position"] == first and r["generated_token_count"] == len(g), "EOS/count mismatch")
        require((ended and first == len(g)) or (not ended and len(g) == o["output_tokens"]), "early/late generation stop")
        count = len(g)-1 + int(o["terminal_probe"] and not ended)
        require(r["decode_forward_count"] == count, "127/128/EOS forward boundary error")
        require(r["prefill_first_output_token_id"] == g[0], "Prefill first output mismatch")
        require(r["stop_reason"] == ("eos" if ended else "length"), "wrong stop reason")
        require(r["prompt_length"] > 0 and r["initial_batch_size"] == len(requests), "bad request metadata")
        expected_counts[rid] = count
    nsteps = max(expected_counts.values())
    require([s["decode_step"] for s in data["steps"]] == list(range(1, nsteps+1)), "missing/extra/noncontinuous Decode steps")
    steps = {s["decode_step"]: s for s in data["steps"]}
    token_map = unique(data["tokens"], ("decode_step", "request_id"))
    expected_tokens = set()
    for t, s in steps.items():
        active = [r[0] for r in requests if expected_counts[r[0]] >= t]
        terminal = t == o["output_tokens"]
        require(s["active_request_ids"] == active and s["active_batch_size"] == len(active) > 0, "active request mapping mismatch")
        require(s["initial_batch_size"] == len(requests) and s["phase"] == "decode" and s["input_seq_len"] == 1,
                "Prefill/padding or invalid batch in Decode steps")
        require(s["terminal_probe"] == terminal and (not terminal or o["terminal_probe"]), "invalid terminal probe")
        require(s["forward_id"] == data["prefill"]["forward_count"]+t, "forward id mixes Prefill/Decode")
        require(s["cache_length_before"] == data["prefill"]["padded_width"]+t-1 and
                s["cache_length_after"] == s["cache_length_before"]+1, "cache boundary mismatch")
        for rid in active:
            key = (t, rid)
            expected_tokens.add(key)
            require(key in token_map, "missing valid token")
            tr, req = token_map[key], requests[(rid,)]
            g = req["generated_token_ids"]
            output = None if terminal else g[t]
            after = req["first_eos_position"] is not None and t > req["first_eos_position"]
            require(tr["input_token_id"] == g[t-1] and tr["output_token_id"] == output, "input/next Token identity mismatch")
            require(tr["token_position"] == req["prompt_length"]+t-1, "wrong effective token position/padding")
            require(tr["terminal_probe"] == terminal and tr["is_eos_output"] == (output in eos)
                    and tr["after_eos"] == after, "token EOS/probe flags disagree")
    require(set(token_map) == expected_tokens, "extra/invalid tokens")
    if not m["trace_enabled"]:
        require(not any(data[n] for n in ("raw", "shared", "aggregate", "shared_load", "witness")), "disabled trace has records")
        return dict(passed=True, scope="generation_only_trace_disabled", steps=nsteps)
    route_keys = unique(data["raw"], ("decode_step", "layer_id", "request_id", "route_slot"))
    shared_keys = unique(data["shared"], ("decode_step", "layer_id", "request_id"))
    expected_raw, expected_shared = set(), set()
    for t, rid in expected_tokens:
        tr = token_map[t, rid]
        for lid, spec in layers.items():
            selected = []
            for slot in range(spec["top_k"]):
                key = (t, lid, rid, slot)
                expected_raw.add(key)
                require(key in route_keys, "missing layer/token/slot")
                r = route_keys[key]
                require(r["expert_kind"] == "routed" and 0 <= r["expert_id"] < spec["num_experts"], "invalid routed expert/shared leakage")
                weight = r["routing_weight"]
                require(weight is not None and math.isfinite(weight) and 0 <= weight <= 1, "invalid execution weight")
                selected.append(r["expert_id"])
            require(len(set(selected)) == spec["top_k"], "duplicate expert per token")
            expected_shared.add((t, lid, rid))
            require((t, lid, rid) in shared_keys, "missing shared expert execution")
    require(set(route_keys) == expected_raw and set(shared_keys) == expected_shared, "extra layer/Token/Prefill routes")
    for r in data["raw"] + data["shared"]:
        tr, s = token_map[r["decode_step"], r["request_id"]], steps[r["decode_step"]]
        require(r["token_id"] == tr["input_token_id"] and r["token_position"] == tr["token_position"], "route token attribution mismatch")
        require(all(r[k] == s[k] for k in ("active_batch_size", "terminal_probe", "forward_id"))
                and r["after_eos"] == tr["after_eos"], "route context mismatch")
    require(all(r["expert_kind"] == "shared" and r["expert_id"] == 0 and r["route_slot"] is None
                and r["routing_weight"] is None for r in data["shared"]), "shared schema mismatch")
    rebuilt, rebuilt_shared = aggregate(data, m)
    load_key = ("decode_step", "layer_id", "expert_id")
    require(unique(data["aggregate"], load_key) == unique(rebuilt, load_key), "raw/aggregate mismatch or missing zero rows")
    require(unique(data["shared_load"], load_key) == unique(rebuilt_shared, load_key), "shared aggregate mismatch")
    load_groups = {}
    for r in rebuilt:
        load_groups.setdefault((r["decode_step"], r["layer_id"]), []).append(r["token_load"])
    for s in data["steps"]:
        for spec in inv:
            loads = load_groups[s["decode_step"], spec["layer_id"]]
            require(sum(loads) == s["active_batch_size"]*spec["top_k"] and max(loads) <= s["active_batch_size"], "load conservation failed")
    if m["audit"]:
        witness = unique(data["witness"], ("decode_step", "layer_id", "request_id", "route_slot"))
        require(set(witness) == expected_raw, "dispatch witness coverage mismatch")
        counts = Counter((r["decode_step"], r["layer_id"], r["expert_id"]) for r in data["raw"])
        for key, w in witness.items():
            require(w["expert_id"] == route_keys[key]["expert_id"] and
                    w["expert_input_rows"] == counts[w["decode_step"], w["layer_id"], w["expert_id"]], "dispatch/input witness mismatch")
    else:
        require(not data["witness"], "unexpected audit witnesses")
    return dict(passed=True, scope="actual_dispatch_synthetic" if m["model_origin"].startswith("synthetic") else "actual_dispatch_checkpoint",
                steps=nsteps, layers=len(inv), raw_rows=len(data["raw"]), aggregate_rows=len(rebuilt))


def write_batch(path: Path, data: dict, manifest: dict, patch: str):
    """path is a new attempt owned by the caller; no COMMITTED on any failure."""
    require(not (path/"COMMITTED.json").exists(), "refusing to overwrite committed batch")
    started = time.perf_counter_ns()
    identify(data, manifest)
    data["aggregate"], data["shared_load"] = aggregate(data, manifest) if manifest["trace_enabled"] else ([], [])
    report = validate_data(data, manifest)
    write_started = time.perf_counter_ns()
    for name, relative in PATHS.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        table = pa.Table.from_pylist(data[name], schema=schema(name))
        pq.write_table(table, temporary, compression="zstd", row_group_size=65536)
        temporary.replace(target)
    write_json(path / "prefill_summary.json", data["prefill"])
    (path / "adapter.patch").write_text(patch)
    if manifest["trace_enabled"]:
        arrays = tensor_from_aggregate(data["aggregate"], data["steps"], manifest)
        np.savez_compressed(path / "stats/load_tensor.npz", **arrays)
    for name in ("raw", "aggregate"):
        rows = [r for r in data[name] if r["decode_step"] == 1]
        target = path / f"validation/{name}_step1.csv"
        with target.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[n for n, _ in BASE + FIELDS[name]])
            writer.writeheader()
            writer.writerows(rows)
    manifest.update(status="validated", validation_scope=report["scope"],
                    rows={k: len(data[k]) for k in PATHS},
                    artifact_write_wall_ns=time.perf_counter_ns()-write_started,
                    aggregation_validation_wall_ns=write_started-started)
    write_json(path / "manifest.json", manifest)
    write_json(path / "validation/report.json", report)
    # Re-read storage and validate independently before publishing the commit marker.
    verify_started = time.perf_counter_ns()
    validate_batch(path, require_commit=False)
    manifest["artifact_verify_wall_ns"] = time.perf_counter_ns()-verify_started
    hash_started = time.perf_counter_ns()
    files = {str(p.relative_to(path)): sha256(p) for p in path.rglob("*") if p.is_file()
             and p.name != "COMMITTED.json" and "logs" not in p.relative_to(path).parts}
    manifest["artifact_hash_wall_ns"] = time.perf_counter_ns()-hash_started
    write_json(path / "manifest.json", manifest)
    files["manifest.json"] = sha256(path / "manifest.json")
    write_json(path / "COMMITTED.json", dict(schema_version=SCHEMA_VERSION, files=files))
    return report


def validate_batch(path: Path, require_commit: bool = True, require_checkpoint: bool = False):
    if require_commit:
        commit = read_json(path / "COMMITTED.json")
        require(commit["schema_version"] == SCHEMA_VERSION, "commit schema mismatch")
        for relative, expected in commit["files"].items():
            file = path / relative
            require(file.resolve().is_relative_to(path.resolve()) and file.is_file()
                    and sha256(file) == expected, f"missing/corrupted file: {relative}")
        required = set(PATHS.values()) | {"manifest.json", "prefill_summary.json", "adapter.patch", "validation/report.json"}
        require(required <= set(commit["files"]), "incomplete commit file coverage")
    m = read_json(path / "manifest.json")
    require(m["status"] == "validated", "attempt is not validated")
    if require_checkpoint:
        require(m["model_origin"] == "qwen_checkpoint" and m["trace_enabled"], "synthetic/disabled Trace cannot pass real-model gate")
    data = {"prefill": read_json(path / "prefill_summary.json")}
    for name, relative in PATHS.items():
        table = pq.ParquetFile(path / relative).read()
        require(table.schema.equals(schema(name), check_metadata=True), f"schema mismatch: {name}")
        data[name] = table.to_pylist()
        require(len(data[name]) == m["rows"][name], "manifest row count mismatch")
    report = validate_data(data, m)
    require(report == read_json(path / "validation/report.json"), "validation report mismatch")
    if m["trace_enabled"]:
        if require_commit:
            require("stats/load_tensor.npz" in commit["files"], "tensor missing from commit")
        expected = tensor_from_aggregate(data["aggregate"], data["steps"], m)
        with np.load(path / "stats/load_tensor.npz", allow_pickle=False) as arrays:
            require(set(arrays.files) == set(expected), "NPZ fields mismatch")
            for k, value in expected.items():
                require(arrays[k].dtype == value.dtype and np.array_equal(arrays[k], value), f"NPZ {k} mismatch")
    return report


def replay_expert(path: Path, layer_id: int, expert_id: int, include_terminal_probe: bool = True) -> list[dict]:
    validate_batch(path)
    with np.load(path / "stats/load_tensor.npz", allow_pickle=False) as a:
        layers = a["layer_ids"].tolist()
        require(layer_id in layers and 0 <= expert_id < len(a["expert_ids"]), "unknown layer/expert")
        li = layers.index(layer_id)
        return [dict(batch_id=str(a["batch_id"]), repeat_id=int(a["repeat_id"]), decode_step=int(t),
                     token_load=int(a["load"][i, li, expert_id]), active_batch_size=int(a["active_batch_sizes"][i]),
                     terminal_probe=bool(a["terminal_probe"][i])) for i, t in enumerate(a["decode_steps"]) if include_terminal_probe or not bool(a["terminal_probe"][i])]

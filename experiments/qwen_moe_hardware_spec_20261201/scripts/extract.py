"""Audit actual safetensors and the pinned Transformers implementation offline.

No GPU or full-model allocation is required. Shape/dtype originate in checkpoint
tensors, never config-derived fabricated tensor inventories.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import inspect
import json
import math
from pathlib import Path
import platform
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
REV = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"
WIDTHS = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8,
          "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
PATTERN = re.compile(r"model.layers.(\d+).mlp.(?:experts.(\d+)|(shared_expert)).(gate_proj|up_proj|down_proj).weight$")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors prefix")
        length = struct.unpack("<Q", prefix)[0]
        if length > 100_000_000:
            raise ValueError("Unreasonable header length")
        data = f.read(length)
        if len(data) != length:
            raise ValueError("Truncated safetensors header")
    header = json.loads(data)
    cursor = 0
    entries = sorted(((v["data_offsets"], k, v) for k, v in header.items()
                      if k != "__metadata__"))
    for (start, end), key, value in entries:
        if start != cursor or end < start:
            raise ValueError(f"Gap/overlap or invalid offsets: {key}")
        if any(type(x) is not int or x < 0 for x in value["shape"]):
            raise ValueError(f"Invalid shape: {key}")
        if end - start != math.prod(value["shape"]) * WIDTHS[value["dtype"]]:
            raise ValueError(f"Shape/dtype/byte mismatch: {key}")
        cursor = end
    if path.stat().st_size != 8 + length + cursor:
        raise ValueError("File size does not match tensor payload")
    return header, 8 + length


def validate_index(inventory: dict, index: dict) -> None:
    if set(inventory) != set(index["weight_map"]):
        raise ValueError("Index and actual tensors differ")
    for key, row in inventory.items():
        if row["shard"] != index["weight_map"][key]:
            raise ValueError(f"Wrong shard: {key}")
    if sum(v["bytes"] for v in inventory.values()) != index["metadata"]["total_size"]:
        raise ValueError("Index total_size differs from actual payload")


def expert_groups(inventory: dict, config: dict) -> list[dict]:
    groups: dict = defaultdict(dict)
    for key, row in inventory.items():
        match = PATTERN.fullmatch(key)
        if match:
            layer, expert, shared, projection = match.groups()
            groups[(int(layer), "shared" if shared else "routed", -1 if shared else int(expert))][projection] = key
    output = []
    for (layer, kind, expert), projections in sorted(groups.items()):
        if set(projections) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError("Missing expert projection")
        g, u, d = [inventory[projections[p]]["shape"] for p in ("gate_proj", "up_proj", "down_proj")]
        if g != u or d != g[::-1] or len(g) != 2:
            raise ValueError("Incompatible expert matrix shapes")
        expected_width = config["moe_intermediate_size" if kind == "routed" else "shared_expert_intermediate_size"]
        if g != [expected_width, config["hidden_size"]]:
            raise ValueError("Actual weight disagrees with config")
        output.append({"layer": layer, "kind": kind, "expert": None if kind == "shared" else expert,
                       "tensors": projections, "gate_shape": g, "up_shape": u, "down_shape": d,
                       "parameters": sum(inventory[k]["parameters"] for k in projections.values()),
                       "bytes": sum(inventory[k]["bytes"] for k in projections.values())})
    expected = {(l, "routed", e) for l in range(config["num_hidden_layers"]) for e in range(config["num_experts"])}
    expected |= {(l, "shared", -1) for l in range(config["num_hidden_layers"])}
    if set(groups) != expected:
        raise ValueError("Layer/expert IDs do not cover config exactly")
    return output


def quantity(n: int) -> dict:
    return {"bytes": n, "MiB": n / 2**20, "GiB": n / 2**30, "GB_decimal": n / 1e9}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing output is never overwritten")
    parser.add_argument("--range-evidence", action="store_true", help="All real headers plus sampled full tensor payloads; no full-shard hash claim")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    import torch
    import transformers
    import safetensors
    from safetensors import safe_open
    from transformers.models.qwen2_moe import modeling_qwen2_moe as modeling
    from transformers.models.qwen2_moe import configuration_qwen2_moe as configuration
    if transformers.__version__ != "4.46.3":
        raise ValueError("This audited implementation requires Transformers 4.46.3")
    for module in (modeling, configuration):
        installed = Path(inspect.getfile(module))
        if installed.read_bytes() != (ROOT / "sources" / installed.name).read_bytes():
            raise ValueError(f"Installed module differs from official source: {installed}")
    config = json.loads((ROOT / "sources/config.json").read_text())
    index = json.loads((ROOT / "sources/model.safetensors.index.json").read_text())
    api = json.loads((ROOT / "sources/model_api.json").read_text())
    assert api["sha"] == REV
    official = {s["rfilename"]: s for s in api["siblings"]}
    for filename in ("config.json", "model.safetensors.index.json", "LICENSE", "README.md"):
        data = (ROOT / "sources" / filename).read_bytes()
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_blob != official[filename]["blobId"]:
            raise ValueError(f"Official Git blob mismatch: {filename}")
    inventory = {}
    shard_records = []
    if args.range_evidence:
        from range_inventory import inspect_ranges
        inventory, shard_records = inspect_ranges(ROOT, out, official)
    for name in ([] if args.range_evidence else sorted(set(index["weight_map"].values()))):
        path = ROOT / "weights" / name
        digest = sha_file(path)
        if digest != official[name]["lfs"]["sha256"]:
            raise ValueError(f"Official SHA256 mismatch: {name}")
        header, payload_start = read_header(path)
        dump(out / (name + ".header.json"), header)
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                tensor = tensors.get_tensor(key)
                h = header[key]
                if list(tensor.shape) != h["shape"] or tensor.numel() * tensor.element_size() != h["data_offsets"][1] - h["data_offsets"][0]:
                    raise ValueError(f"Materialized tensor disagrees with header: {key}")
                if key in inventory:
                    raise ValueError(f"Duplicate tensor: {key}")
                inventory[key] = {"shape": list(tensor.shape), "storage_dtype": h["dtype"],
                                  "tensor_dtype": str(tensor.dtype), "parameters": tensor.numel(),
                                  "bytes": tensor.numel() * tensor.element_size(), "shard": name,
                                  "payload_relative_offsets": h["data_offsets"],
                                  "file_absolute_offsets": [x + payload_start for x in h["data_offsets"]],
                                  "contiguous": tensor.is_contiguous(), "stride": list(tensor.stride()),
                                  "tensor_sha256": hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()}
                del tensor
        shard_records.append({"file": name, "sha256": digest, "official_sha256_match": True,
                              "file_bytes": path.stat().st_size, "header_and_prefix_bytes": payload_start})
        print(f"Audited {name}: {len(inventory)} cumulative tensors", flush=True)
    validate_index(inventory, index)
    groups = expert_groups(inventory, config)
    # Instantiate only meta tensors to verify module topology and untied Parameter identities.
    cfg = configuration.Qwen2MoeConfig(**config)
    with torch.device("meta"):
        model = modeling.Qwen2MoeForCausalLM(cfg)
    state = model.state_dict()
    assert set(state) == set(inventory)
    assert all(list(v.shape) == inventory[k]["shape"] for k, v in state.items())
    mlps = [layer.mlp for layer in model.model.layers]
    params = [p for m in mlps for p in m.parameters()]
    assert len({id(p) for p in params}) == len(params)
    assert all(isinstance(m, modeling.Qwen2MoeSparseMoeBlock) for m in mlps)
    assert all(isinstance(e, modeling.Qwen2MoeMLP) for m in mlps for e in [*m.experts, m.shared_expert])
    class_ranges = {node.name: [node.lineno, node.end_lineno] for node in ast.parse((ROOT / "sources/modeling_qwen2_moe.py").read_text()).body if isinstance(node, ast.ClassDef)}
    provenance = {"schema_version": "1.0", "model_id": api["id"], "model_revision": REV,
                  "implementation": "Transformers v4.46.3", "python": platform.python_version(),
                  "torch": torch.__version__, "safetensors": safetensors.__version__,
                  "evidence": ("all actual shard headers fetched via verified HTTP Range; 14 full tensor payloads sampled; full shard SHA256 NOT verified" if args.range_evidence else "complete official checkpoint; SHA256 verified; every tensor materialized with safe_open"),
                  "range_evidence": args.range_evidence,
                  "source_sha256": {p.name: sha_file(p) for p in sorted((ROOT / "sources").iterdir()) if p.is_file()},
                  "source_class_line_ranges": class_ranges, "shards": shard_records}
    provenance["metadata_git_blob_verification"] = "config/index/LICENSE/README match official API blob IDs"
    provenance["audit_script_sha256"] = {p.name: sha_file(p) for p in sorted((ROOT / "scripts").glob("*.py"))}
    dump(out / "provenance.json", provenance)
    layers = []
    for layer, m in enumerate(mlps):
        selected = [e for e in groups if e["layer"] == layer]
        layers.append({"layer": layer, "routed_experts": len(m.experts), "top_k": m.top_k,
                       "shared_experts": 1, "shared_width": m.shared_expert.intermediate_size,
                       "expert_weight_bytes": sum(e["bytes"] for e in selected),
                       "router_weight": f"model.layers.{layer}.mlp.gate.weight",
                       "shared_gate_weight": f"model.layers.{layer}.mlp.shared_expert_gate.weight"})
    hashes = [inventory[k]["tensor_sha256"] for e in groups for k in e["tensors"].values()]
    architecture = {"provenance": "provenance.json", "transformer_layers": len(mlps), "moe_layers": len(mlps),
                    "routed_experts_per_layer": len(mlps[0].experts), "top_k": mlps[0].top_k,
                    "shared_experts_per_layer": 1, "routed_experts_total": sum(len(m.experts) for m in mlps),
                    "shared_experts_total": len(mlps), "all_layers_consistent": True,
                    "norm_topk_prob": cfg.norm_topk_prob, "mlp_only_layers_effective": cfg.mlp_only_layers,
                    "layer_weights_independent": {"distinct_parameter_objects": True, "nonoverlapping_checkpoint_storage": True,
                                                  "distinct_expert_matrix_contents": None if args.range_evidence else len(set(hashes)) == len(hashes),
                                                  "unique_matrix_hashes": len({h for h in hashes if h is not None}), "matrices": len(hashes),
                                                  "content_comparison_scope": "sampled payloads only" if args.range_evidence else "all matrices",
                                                  "meaning": "No layer/expert weight tying; shared expert means shared across tokens within its layer."},
                    "evidence_kinds": {"layer_expert_counts": "actual weight inventory + instantiated source modules", "top_k": "config + actual Python module attribute/forward (not encoded in weights)"},
                    "layers": layers}
    dump(out / "expert_architecture.json", architecture)
    ffn = {"provenance": "provenance.json", "evidence_kind": "audited source + all actual matrix keys/shapes",
           "source": {"file": "../../sources/modeling_qwen2_moe.py", "relative_to": "this report directory", "classes": {k: class_ranges[k] for k in ("Qwen2MoeMLP", "Qwen2MoeSparseMoeBlock", "Qwen2MoeDecoderLayer", "Qwen2MoeRMSNorm")}},
           "ffn_type": "SwiGLU", "activation": "SiLU", "matrix_layout": "[out_features, in_features]",
           "expert_formula_row_vectors": "F_e(X) = (SiLU(X @ W_gate_e.T) * (X @ W_up_e.T)) @ W_down_e.T",
           "matches_requested_formula": True, "elementwise_operation": "Hadamard multiply", "bias": False,
           "internal_normalization": None, "internal_extra_scaling": None, "internal_dropout": None,
           "routing": {"logits": "X @ W_router.T", "softmax": "FP32 over all 60 experts", "selection": "top-4",
                       "topk_renormalization": False, "cast": "selected probabilities cast to hidden_states.dtype",
                       "combine": "sum_{e in top4} p_e * F_e(X), via index_add_"},
           "shared_expert": {"formula": "sigmoid(X @ W_shared_gate.T) * F_shared(X)", "always_active": True,
                             "shared_gate_shape": inventory["model.layers.0.mlp.shared_expert_gate.weight"]["shape"]},
           "moe_formula": "M(X) = sum_{e in Top4(softmax(X W_router.T))} p_e F_e(X) + sigmoid(X W_shared_gate.T) F_shared(X)",
           "layer_context": "X = post_attention_layernorm(H); H_out = H + M(X). RMSNorm and residual are outside the expert.",
           "auxiliary_loss": "router_aux_loss_coef=0.001 affects optional training loss, not inference expert scaling"}
    dump(out / "expert_ffn_structure.json", ffn)
    dump(out / "expert_matrix_shapes.json", {"provenance": "provenance.json", "evidence_kind": "actual serialized tensor descriptors + sampled materialized tensors" if args.range_evidence else "actual tensors",
         "layout": "contiguous row-major [output,input]; nn.Linear computes X @ W.T",
         "gate_up_fused_in_checkpoint": False, "expert_group_dimension_in_checkpoint": False,
         "quantization": "No quantized checkpoint tensors; all observed tensor dtypes recorded individually",
         "expert_count": len(groups), "expert_matrix_count": len(hashes), "experts": groups,
         "all_tensors": inventory})
    categories = defaultdict(lambda: {"parameters": 0, "bytes": 0, "tensors": 0})
    for key, row in inventory.items():
        if ".mlp.experts." in key:
            category = "routed_experts"
        elif ".mlp.shared_expert." in key:
            category = "shared_experts"
        elif ".mlp.shared_expert_gate." in key:
            category = "shared_gates"
        elif ".mlp.gate." in key:
            category = "routers"
        else:
            category = "non_moe"
        for field in ("parameters", "bytes"):
            categories[category][field] += row[field]
        categories[category]["tensors"] += 1
    for value in categories.values():
        value.update(quantity(value["bytes"]))
    routed = next(e for e in groups if e["kind"] == "routed")
    shared = next(e for e in groups if e["kind"] == "shared")
    storage = {"provenance": "provenance.json", "evidence_kind": "derived from actual serialized tensor shape/dtype and byte offsets" if args.range_evidence else "derived from actual tensor numel and element_size",
               "one_routed_expert": {"parameters": routed["parameters"], **quantity(routed["bytes"])},
               "one_shared_expert": {"parameters": shared["parameters"], **quantity(shared["bytes"])},
               "categories": dict(categories), "per_layer": [],
               "all_experts": quantity(categories["routed_experts"]["bytes"] + categories["shared_experts"]["bytes"]),
               "all_model": {"parameters": sum(v["parameters"] for v in inventory.values()), **quantity(sum(v["bytes"] for v in inventory.values()))},
               "checkpoint_files": quantity(sum(s["file_bytes"] for s in shard_records)),
               "exclusions": ["KV cache", "activation/scratch buffers", "ECC", "alignment/padding", "replication", "allocator overhead", "metadata except checkpoint_files"],
               "active_ffn_weights_per_token_per_layer": quantity(cfg.num_experts_per_tok * routed["bytes"] + shared["bytes"]),
               "active_weight_note": "Unique active FFN payload, not measured traffic; caching and batching change traffic.",
               "ffn_macs_per_token_per_layer": cfg.num_experts_per_tok * routed["parameters"] + shared["parameters"]}
    for l in layers:
        subset = [e for e in groups if e["layer"] == l["layer"]]
        storage["per_layer"].append({"layer": l["layer"], "routed_bytes": sum(e["bytes"] for e in subset if e["kind"] == "routed"),
                                     "shared_bytes": sum(e["bytes"] for e in subset if e["kind"] == "shared"),
                                     "expert_total_bytes": sum(e["bytes"] for e in subset),
                                     "router_bytes": inventory[l["router_weight"]]["bytes"],
                                     "shared_gate_bytes": inventory[l["shared_gate_weight"]]["bytes"]})
    dump(out / "expert_storage_report.json", storage)
    # Precision report is completed using a real-weight runtime probe, not inferred solely from config.
    from probe import run_probe
    runtime = run_probe(ROOT, inventory, config, out, range_evidence=args.range_evidence)
    precision = {"provenance": "provenance.json", "weight_storage_dtype_counts": dict(Counter(r["tensor_dtype"] for r in inventory.values())),
                 "config_default_dtype": config["torch_dtype"], "config_recorded_transformers_version": config["transformers_version"],
                 "implementation_actually_checked": transformers.__version__, "runtime": runtime,
                 "accumulator_dtype": {"value": None, "status": "not observable from safetensors or Python tensor hooks",
                                       "reason": "nn.Linear delegates GEMM to backend; BF16 output does not prove FP32 internal accumulation. GPU kernels, reduction flags and fusion can change numerics."},
                 "hardware_contract": {"MAC_input": "BF16", "MAC_accumulator": "FP32", "status": "CE-DP-PIM design requirement supplied by user, not a model measurement",
                                       "boundary": "Round/cast FP32 projection results to BF16 at reference operator boundaries; fused higher precision requires tolerance validation."},
                 "load_policy": "torch_dtype=auto selects checkpoint/config dtype; explicit BF16/FP32 overrides and autocast change compute tensors. Bare constructor uses PyTorch default (normally FP32).",
                 "GPU_inference_measured_this_run": False}
    dump(out / "expert_precision_report.json", precision)
    from report import write_reports
    write_reports(out, architecture, storage, precision, range_evidence=args.range_evidence)
    dump(out / "artifact_hashes.json", {p.name: sha_file(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps({"tensor_count": len(inventory), "expert_matrices": len(hashes), "model_bytes": storage["all_model"]["bytes"], "status": "PASS"}), flush=True)


if __name__ == "__main__":
    main()

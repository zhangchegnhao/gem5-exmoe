"""Real checkpoint CPU operator-boundary dtype and forward consistency probes."""
import json
from pathlib import Path


def run_probe(root: Path, inventory: dict, config: dict, output: Path, range_evidence=False) -> dict:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
    from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
    torch.set_num_threads(4)
    torch.manual_seed(20261201)
    cfg = Qwen2MoeConfig(**config)
    records = []

    def weight(key: str):
        if range_evidence:
            data = bytearray((root / "sources/ranges" / (key + ".bin")).read_bytes())
            tensor = torch.frombuffer(data, dtype=torch.bfloat16).reshape(inventory[key]["shape"]).clone()
            assert tensor.numel() * tensor.element_size() == inventory[key]["bytes"]
            return tensor
        with safe_open(root / "weights" / inventory[key]["shard"], framework="pt", device="cpu") as f:
            return f.get_tensor(key).clone()

    def mlp(prefix: str, width: int, dtype):
        with torch.device("meta"):
            module = Qwen2MoeMLP(cfg, intermediate_size=width)
        module.load_state_dict({name: weight(prefix + name).to(dtype) for name in module.state_dict()}, assign=True)
        return module.eval()

    with torch.inference_mode():
        for dtype in (torch.bfloat16, torch.float32):
            for layer, expert in ((0, 0), (12, 17), (23, 59), (0, None)):
                prefix = f"model.layers.{layer}.mlp." + ("shared_expert." if expert is None else f"experts.{expert}.")
                width = cfg.shared_expert_intermediate_size if expert is None else cfg.moe_intermediate_size
                module = mlp(prefix, width, dtype)
                for tokens in (1, 3):
                    x = torch.randn(tokens, cfg.hidden_size).to(dtype)
                    hooks = []
                    seen = {}
                    def hook(name):
                        def capture(mod, args, result):
                            seen[name] = {"input_dtype": str(args[0].dtype), "output_dtype": str(result.dtype),
                                          "output_shape": list(result.shape)}
                        return capture
                    for name in ("gate_proj", "up_proj", "down_proj", "act_fn"):
                        hooks.append(getattr(module, name).register_forward_hook(hook(name)))
                    actual = module(x)
                    for h in hooks:
                        h.remove()
                    gate = F.linear(x, module.gate_proj.weight)
                    up = F.linear(x, module.up_proj.weight)
                    activated = F.silu(gate)
                    product = activated * up
                    expected = F.linear(product, module.down_proj.weight)
                    assert torch.equal(actual, expected)
                    assert torch.isfinite(actual).all()
                    records.append({"layer": layer, "expert": expert, "kind": "shared" if expert is None else "routed",
                                    "tokens": tokens, "weight_compute_dtype": str(module.gate_proj.weight.dtype),
                                    "activation_dtype": str(x.dtype), "operators": seen,
                                    "hadamard_dtype": str(product.dtype), "output_dtype": str(actual.dtype),
                                    "formula_bitwise_match": True, "all_outputs_finite": True})
                del module
        if range_evidence:
            flat = torch.randn(1, cfg.hidden_size).to(torch.bfloat16)
            logits = F.linear(flat, weight("model.layers.0.mlp.gate.weight"))
            probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
            selected_probs, ids = probabilities.topk(cfg.num_experts_per_tok, dim=-1)
            shared_gate = torch.sigmoid(F.linear(flat, weight("model.layers.0.mlp.shared_expert_gate.weight")))
            shared_module = mlp("model.layers.0.mlp.shared_expert.", cfg.shared_expert_intermediate_size, torch.bfloat16)
            shared = shared_gate * shared_module(flat)
            partial = {"layer": 0, "scope": "actual router, topk/cast and shared gate; full routed aggregation not executed",
                       "router_logits_dtype": str(logits.dtype), "softmax_dtype": str(probabilities.dtype),
                       "selected_probability_dtype_after_cast": str(selected_probs.to(flat.dtype).dtype),
                       "selected_probability_sum_before_cast": selected_probs.sum().item(),
                       "selected_experts": ids.tolist(), "shared_gate_dtype": str(shared_gate.dtype),
                       "shared_weighted_output_dtype": str(shared.dtype), "all_outputs_finite": bool(torch.isfinite(shared).all())}
            result = {"device": "cpu", "torch": torch.__version__, "autocast": False, "seed": 20261201,
                      "threads": 4, "input": "synthetic random activations; real sampled checkpoint payloads",
                      "scope": "operator-visible dtypes; no backend accumulator claim; all-layer structure from actual headers",
                      "expert_cases": records, "complete_moe_case": None, "router_shared_case": partial}
            (output / "runtime_probe.json").write_text(json.dumps(result, indent=2) + "\n")
            return result
        # Full real layer-0 MoE (60 routed plus shared), with one decode token.
        with torch.device("meta"):
            block = Qwen2MoeSparseMoeBlock(cfg)
        prefix = "model.layers.0.mlp."
        block.load_state_dict({name: weight(prefix + name) for name in block.state_dict()}, assign=True)
        block.eval()
        x = torch.randn(1, 1, cfg.hidden_size).to(torch.bfloat16)
        actual, logits = block(x)
        flat = x.view(-1, cfg.hidden_size)
        probabilities = F.softmax(block.gate(flat), dim=-1, dtype=torch.float32)
        selected_probs, ids = probabilities.topk(cfg.num_experts_per_tok, dim=-1)
        routed_probs = selected_probs.to(flat.dtype)
        reference = torch.zeros_like(flat)
        for e in sorted(ids[0].tolist()):
            slot = (ids[0] == e).nonzero().item()
            reference[0] += block.experts[e](flat)[0] * routed_probs[0, slot]
        shared_gate = F.sigmoid(block.shared_expert_gate(flat))
        shared = shared_gate * block.shared_expert(flat)
        reference += shared
        assert torch.equal(actual.view_as(reference), reference)
        assert torch.isfinite(actual).all()
        moe = {"layer": 0, "input_shape": list(x.shape), "input_dtype": str(x.dtype),
               "router_logits_dtype": str(logits.dtype), "softmax_dtype": str(probabilities.dtype),
               "selected_probability_dtype_before_cast": str(selected_probs.dtype),
               "selected_probability_dtype_after_cast": str(routed_probs.dtype), "selected_experts": ids.tolist(),
               "selected_probability_sum_before_cast": selected_probs.sum().item(),
               "topk_renormalization": False, "shared_gate_dtype": str(shared_gate.dtype),
               "shared_weighted_output_dtype": str(shared.dtype), "combine_buffer_dtype": str(reference.dtype),
               "output_dtype": str(actual.dtype), "formula_bitwise_match": True, "all_outputs_finite": True}
    result = {"device": "cpu", "torch": torch.__version__, "autocast": False, "seed": 20261201,
              "threads": 4, "input": "synthetic random activations; real checkpoint weights",
              "scope": "operator-visible dtypes; no backend accumulator claim; no end-to-end language model run",
              "expert_cases": records, "complete_moe_case": moe}
    (output / "runtime_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

"""Real PyTorch operators; intentionally no simulator or measurement code here."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass
class Operator:
    run: Callable
    reference: Callable
    implementation: str
    metadata: dict


def route_slots(tokens: int, experts: int, top_k: int, routing: str) -> list[int]:
    # Unique experts within each token. "Skewed" sends every token to the same top_k experts.
    return [((t*top_k if routing == "balanced" else 0) + slot) % experts
            for t in range(tokens) for slot in range(top_k)]


def build_operator(case: dict, device: torch.device, backend: str) -> Operator:
    p, kind = case["params"], case["kind"]
    dtype = getattr(torch, case["dtype"])
    generator = torch.Generator(device=device).manual_seed(case["seed"])

    def rand(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator) * scale

    if kind == "gemm":
        x = rand(p["m"], p["k"])
        w = rand(p["k"], p["n"], scale=1/math.sqrt(p["k"]))
        return Operator(lambda: x @ w, lambda: x.float() @ w.float(),
                        "torch.matmul; eager; no bias", {})
    if kind == "expert":
        t, h, i = (p[k] for k in ("tokens", "hidden", "intermediate"))
        x, gate, up, down = rand(t, h), rand(h, i, scale=1/math.sqrt(h)), rand(h, i, scale=1/math.sqrt(h)), rand(i, h, scale=1/math.sqrt(i))

        def reference():
            g = x.float() @ gate.float()
            return (g * torch.sigmoid(g) * (x.float() @ up.float())) @ down.float()

        return Operator(lambda: (F.silu(x @ gate) * (x @ up)) @ down, reference,
                        "three torch.matmul + SiLU + multiply; single expert, eager, unfused", {})
    if kind == "attention":
        b, s, h, kv, d = (p[k] for k in ("batch", "context", "q_heads", "kv_heads", "head_dim"))
        q, k, v = rand(b, h, 1, d), rand(b, kv, s, d), rand(b, kv, s, d)
        selected = SDPBackend.FLASH_ATTENTION if backend == "flash" else SDPBackend.MATH

        def run():
            # One NEWEST query attends to all provided cached keys. Non-square causal=True
            # would use a top-left mask and incorrectly restrict this decode workload.
            with sdpa_kernel(selected):
                return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0,
                                                      is_causal=False, enable_gqa=h != kv)

        def reference():
            keys = k.float().repeat_interleave(h//kv, dim=1)
            values = v.float().repeat_interleave(h//kv, dim=1)
            scores = (q.float() @ keys.transpose(-2, -1)) / math.sqrt(d)
            return torch.softmax(scores, dim=-1) @ values

        return Operator(run, reference, f"torch SDPA forced {backend}; contiguous KV; query_length=1",
                        {"query_position": "last; all supplied KV visible", "kv_append_included": False,
                         "rope_included": False, "paged_kv": False, "attention_backend": backend})
    if kind == "router":
        t, h, e, top_k = (p[k] for k in ("tokens", "hidden", "experts", "top_k"))
        x, w = rand(t, h), rand(h, e, scale=1/math.sqrt(h))

        def select(logits):
            weights, indices = torch.topk(torch.softmax(logits.float(), dim=-1), top_k, dim=-1)
            return weights / weights.sum(dim=-1, keepdim=True), indices

        # Match the specified low-precision projection output before FP32 softmax.
        return Operator(lambda: select(x @ w), lambda: select((x.float() @ w.float()).to(dtype)),
                        "FP16/BF16 matmul + FP32 softmax + topk + weight normalization; eager", {})
    t, h, e, top_k = (p[k] for k in ("tokens", "hidden", "experts", "top_k"))
    slots = route_slots(t, e, top_k, p["routing"])
    reference_order = sorted(range(len(slots)), key=lambda idx: slots[idx])
    expert_ids = torch.tensor(slots, dtype=torch.int64, device=device)
    meta = {"route_origin": "synthetic; NOT a real model routing trace", "expert_ids_by_token":
            [slots[start:start+top_k] for start in range(0, len(slots), top_k)],
            "tokens_per_expert": [slots.count(expert) for expert in range(e)],
            "top_k_weights": "uniform 1/top_k", "cross_gpu_communication": False}
    if kind == "dispatch":
        x = rand(t, h)

        def run():
            order = torch.argsort(expert_ids, stable=True)
            return x.index_select(0, order // top_k), order

        def reference():
            return (torch.stack([x[index//top_k] for index in reference_order]).float(),
                    torch.tensor(reference_order, device=device, dtype=torch.int64))

        return Operator(run, reference, "stable argsort(expert_ids) + index_select; returns packed rows and slot order", meta)
    payload = rand(t*top_k, h)
    destinations = torch.tensor([slot//top_k for slot in reference_order], dtype=torch.int64, device=device)
    weights = torch.full((t*top_k, 1), 1/top_k, device=device, dtype=torch.float32)

    def run():
        output = torch.zeros((t, h), dtype=torch.float32, device=device)
        output.index_add_(0, destinations, payload.float()*weights)
        return output.to(dtype)

    def reference():
        return torch.stack([torch.stack([payload[pos].float()/top_k
                                        for pos, slot in enumerate(reference_order) if slot//top_k == token]).sum(0)
                            for token in range(t)])

    return Operator(run, reference, "FP32 weighted index_add into zeroed buffer + cast; single GPU; atomic order may vary", meta)


def validate_operator(op: Operator, dtype: str) -> dict:
    """FP32 arithmetic reference, plus exact index checks; performed outside the ROI."""
    actual, expected = op.run(), op.reference()
    actual = actual if isinstance(actual, tuple) else (actual,)
    expected = expected if isinstance(expected, tuple) else (expected,)
    if len(actual) != len(expected):
        raise AssertionError("output arity mismatch")
    tolerance = 0.02 if dtype == "float16" else 0.08
    max_error = 0.0
    for result, reference in zip(actual, expected):
        if result.is_floating_point():
            torch.testing.assert_close(result.float(), reference.float(), rtol=tolerance, atol=tolerance)
            max_error = max(max_error, (result.float()-reference.float()).abs().max().item())
        else:
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
    return {"passed": True, "reference": "FP32 arithmetic / explicit permutation and reduction",
            "rtol": tolerance, "atol": tolerance, "max_abs_error": max_error,
            "integer_outputs": "exact; router near-tie changes fail validation"}

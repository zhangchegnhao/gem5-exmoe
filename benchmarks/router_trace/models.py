"""CPU mock uses the real HF class with tiny random parameters, never checkpoint weights."""
from __future__ import annotations

import inspect
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen2MoeConfig, Qwen2MoeForCausalLM

from .adapter import inventory, instrumented_forward
from .common import MODEL_ID, REVISION, ROOT, read_json, require, sha256


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def mock_model(layers: int = 3, experts: int = 8, top_k: int = 4,
               dtype: torch.dtype = torch.float32, mlp_only_layers=None):
    config = Qwen2MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
                           num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=2,
                           moe_intermediate_size=8, shared_expert_intermediate_size=16,
                           num_experts=experts, num_experts_per_tok=top_k, norm_topk_prob=False,
                           max_position_embeddings=4096, pad_token_id=0, eos_token_id=0,
                           mlp_only_layers=mlp_only_layers, attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    return Qwen2MoeForCausalLM(config).to(dtype=dtype).eval()


def load_qwen(snapshot: Path):
    """Offline-only loader: the operator must provide a predownloaded fixed snapshot."""
    instrumented_forward()
    require(torch.cuda.is_available(), "CUDA unavailable; no model weights loaded")
    require(sha256(snapshot / "config.json") == sha256(ROOT / "provenance/qwen_config.json"),
            "model config differs from reviewed revision")
    require("num_logits_to_keep" in inspect.signature(Qwen2MoeForCausalLM.forward).parameters,
            "last-token logits API missing")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = Qwen2MoeForCausalLM.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map={"": 0}, attn_implementation="sdpa").eval()
    expected = read_json(ROOT / "provenance/qwen_config.json")
    require(len(model.model.layers) == expected["num_hidden_layers"], "Transformer layer count mismatch")
    spec = inventory(model)
    require(len(spec) == 24 and [s["layer_id"] for s in spec] == list(range(24)), "expected 24 MoE layers")
    require(all(s["num_experts"] == 60 and s["top_k"] == 4 and not s["norm_topk_prob"]
                and s["shared_experts"] == 1 for s in spec), "Qwen routing inventory mismatch")
    require(sum(p.numel() for p in model.parameters()) == 14315784192, "parameter count mismatch")
    require(all(p.device.type == "cuda" and p.dtype == torch.bfloat16 for p in model.parameters()),
            "parameters offloaded or not BF16")
    # Qwen pads embedding vocabulary beyond the actual tokenizer size.
    require(len(tokenizer) <= model.config.vocab_size and
            max(tokenizer.get_vocab().values()) < model.config.vocab_size,
            "tokenizer IDs exceed model vocabulary")
    return model, tokenizer

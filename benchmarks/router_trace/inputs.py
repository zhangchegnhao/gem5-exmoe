"""Offline prompt manifests and deterministic, batch-preserving experiment plans."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import re

from .common import MODEL_ID, REVISION, digest, read_json, require

CONFIG_KEYS = {"schema_version", "experiment_id", "dataset_id", "backend", "purpose", "seed",
               "prompt_length", "decode", "batch_sizes", "repeats", "audit", "trace_enabled",
               "max_buffer_bytes", "mock_layers", "mock_experts", "mock_top_k", "max_batches_per_size"}


def load_config(path: Path) -> dict:
    c = read_json(path)
    require(set(c) == CONFIG_KEYS and c["schema_version"] == 1, "unexpected config fields/version")
    require(re.fullmatch(r"[A-Za-z0-9_-]+", c["experiment_id"]) is not None, "unsafe experiment_id")
    require(c["backend"] in ("mock", "qwen") and c["purpose"] in ("local", "smoke", "stress", "full"), "bad backend/purpose")
    for k in ("seed", "prompt_length", "repeats", "max_buffer_bytes", "mock_layers", "mock_experts", "mock_top_k"):
        require(type(c[k]) is int and (c[k] >= 0 if k == "seed" else c[k] > 0), f"invalid {k}")
    require(c["seed"] < 2**32 and c["mock_top_k"] <= c["mock_experts"], "seed/top_k bounds")
    require(type(c["audit"]) is bool and type(c["trace_enabled"]) is bool, "invalid trace flags")
    require(c["repeats"] <= 65536, "repeat_id uint16 limit exceeded")
    bs = c["batch_sizes"]
    require(isinstance(bs, list) and bs and len(set(bs)) == len(bs) and
            all(type(b) is int and b in (1, 4, 8, 16, 32, 64) for b in bs), "invalid batch sizes")
    require(c["max_batches_per_size"] is None or
            (type(c["max_batches_per_size"]) is int and c["max_batches_per_size"] > 0), "invalid batch limit")
    d = c["decode"]
    require(set(d) == {"output_tokens", "terminal_probe", "mode", "prefill_chunk", "eos_ids"}, "invalid decode fields")
    require(type(d["output_tokens"]) is int and d["output_tokens"] > 0 and
            type(d["prefill_chunk"]) is int and d["prefill_chunk"] > 0 and
            type(d["terminal_probe"]) is bool and d["mode"] in ("fixed_active", "natural_eos"), "invalid decode options")
    require(isinstance(d["eos_ids"], list) and d["eos_ids"] and
            all(type(v) is int and v >= 0 for v in d["eos_ids"]), "invalid EOS IDs")
    if c["backend"] == "qwen":
        require(c["prompt_length"] == 2048 and d["eos_ids"] == [151643, 151645], "Qwen prompt/EOS protocol differs")
        if c["purpose"] in ("full", "stress"):
            require(d["output_tokens"] == 128, "full/stress must preserve 128 output tokens")
        if c["purpose"] == "full":
            require(bs == [1, 4, 8, 16, 32, 64] and c["max_batches_per_size"] is None and c["trace_enabled"], "incomplete full matrix")
    return c


def load_prompts(path: Path, config: dict) -> dict:
    m = read_json(path)
    require(m["schema_version"] == "router-prompts/1.0" and m["dataset_id"] == config["dataset_id"], "dataset/version mismatch")
    prompts = m["prompts"]
    require(prompts and len({p["prompt_id"] for p in prompts}) == len(prompts), "empty/duplicate prompts")
    for p in prompts:
        ids, mask = p["input_ids"], p["attention_mask"]
        require(len(ids) == len(mask) > 0 and all(type(t) is int and t >= 0 for t in ids), "invalid input IDs")
        require(all(type(v) is int and v in (0, 1) for v in mask) and mask == sorted(mask) and sum(mask) > 0, "invalid left padding")
        require(digest({"input_ids": ids, "attention_mask": mask}) == p["token_sha256"], "prompt hash mismatch")
        require(isinstance(p["source"], str) and bool(p["source"]) and p.get("provenance"), "source provenance missing")
        if config["backend"] == "qwen":
            require(sum(mask) == config["prompt_length"] and len(ids) == config["prompt_length"], "Qwen needs exactly 2048 effective tokens")
            require(m["tokenizer_model"] == MODEL_ID and m["tokenizer_revision"] == REVISION and
                    m.get("tokenizer_files_sha256"), "tokenizer provenance missing")
            require(not m.get("synthetic", True), "synthetic prompts cannot masquerade as Mixed")
        else:
            require(len(ids) <= config["prompt_length"], "mock prompt too long")
    return m


def plan_batches(config: dict, manifest: dict) -> list[dict]:
    groups = OrderedDict()
    for index, p in enumerate(manifest["prompts"]):
        groups.setdefault(p["cohort_id"], []).append(index)
    batches = []
    for repeat in range(config["repeats"]):
        for b in config["batch_sizes"]:
            count = 0
            for cohort, indices in groups.items():
                require(re.fullmatch(r"[A-Za-z0-9_-]+", cohort) is not None, "unsafe cohort id")
                require(len(indices) % b == 0, f"cohort {cohort} is not divisible by BS={b}; no silent dropping")
                for group, begin in enumerate(range(0, len(indices), b)):
                    if config["max_batches_per_size"] is not None and count >= config["max_batches_per_size"]:
                        continue
                    batches.append(dict(repeat_id=repeat, batch_size=b,
                                        batch_id=f"b{b:03d}-{cohort}-g{group:03d}",
                                        prompt_indices=indices[begin:begin+b]))
                    count += 1
    return batches

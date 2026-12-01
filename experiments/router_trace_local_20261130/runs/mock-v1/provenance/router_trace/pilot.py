"""Optional on-server original-vs-instrumented numerical equivalence gate."""
from __future__ import annotations

import torch

from .adapter import Adapter
from .collector import Collector
from .common import require
from .decode import run_decode


def verify_equivalence(model, prompts, options) -> dict:
    """Diagnostic only: full last-token logits copied per forward, outside perf runs."""
    original_logits, observed_logits = [], []

    def save_to(target):
        def save(module, args, output):
            target.append(output.logits.detach().cpu().clone())
        return save

    handle = model.register_forward_hook(save_to(original_logits))
    try:
        baseline = run_decode(model, prompts, Collector(False), options)
    finally:
        handle.remove()
    collector = Collector(True, audit=True)
    handle = model.register_forward_hook(save_to(observed_logits))
    try:
        with Adapter(model, collector):
            traced = run_decode(model, prompts, collector, options)
    finally:
        handle.remove()
    require(len(original_logits) == len(observed_logits), "adapter changed forward count")
    for i, (original, observed) in enumerate(zip(original_logits, observed_logits)):
        require(torch.equal(original, observed), f"adapter changed logits at forward {i+1}; inspect kernel determinism")
    require(baseline["tokens"] == traced["tokens"] and baseline["requests"] == traced["requests"], "adapter changed generated sequence")
    return dict(passed=True, comparison="exact logits and generated token IDs", forwards=len(original_logits),
                audited_raw_rows=len(traced["raw"]), checkpoint_validation="caller must label model provenance")

"""Instance-local instrumentation of an exact upstream forward; no package edits."""
from __future__ import annotations

import difflib
import hashlib
import inspect
import textwrap
import types
from pathlib import Path

import transformers
from transformers.models.qwen2_moe import modeling_qwen2_moe as upstream

from .common import require

UPSTREAM_SHA256 = "cbe519cba783a4f3f2909396c66687b703a1f88c7ec4fc31909639abca382391"


def instrumented_forward():
    require(transformers.__version__ == "4.46.3", "requires transformers==4.46.3")
    source_path = Path(inspect.getfile(upstream))
    require(hashlib.sha256(source_path.read_bytes()).hexdigest() == UPSTREAM_SHA256,
            "upstream modeling source hash mismatch; re-review before tracing")
    source = textwrap.dedent(inspect.getsource(upstream.Qwen2MoeSparseMoeBlock.forward))
    patched = source
    taps = {
        "    routing_weights = routing_weights.to(hidden_states.dtype)\n":
            "    self._trace_collector.capture(self._trace_layer, selected_experts, routing_weights, batch_size, sequence_length)\n",
        "        idx, top_x = torch.where(expert_mask[expert_idx])\n":
            "        self._trace_collector.witness(self._trace_layer, expert_idx, top_x, idx)\n",
    }
    for anchor, insertion in taps.items():
        require(patched.count(anchor) == 1, "ambiguous instrumentation anchor")
        patched = patched.replace(anchor, anchor + insertion)
    namespace = dict(vars(upstream))
    exec(compile(patched, "<router_trace:qwen2_moe_4_46_3>", "exec"), namespace)
    diff = "".join(difflib.unified_diff(source.splitlines(True), patched.splitlines(True),
                                     fromfile="upstream.forward", tofile="observed.forward"))
    return namespace["forward"], diff


def inventory(model) -> list[dict]:
    result = []
    for layer_id, layer in enumerate(model.model.layers):
        if isinstance(layer.mlp, upstream.Qwen2MoeSparseMoeBlock):
            m = layer.mlp
            result.append(dict(layer_id=layer_id, moe_layer_index=len(result),
                               num_experts=len(m.experts), top_k=m.top_k,
                               norm_topk_prob=m.norm_topk_prob, shared_experts=1))
    require(bool(result), "no supported MoE layers")
    return result


class Adapter:
    def __init__(self, model, collector):
        forward, self.patch = instrumented_forward()
        self.originals, self.handles = [], []
        self.inventory = inventory(model)
        for spec in self.inventory:
            lid = spec["layer_id"]
            block = model.model.layers[lid].mlp
            require(not hasattr(block, "_trace_collector"), "adapter already installed")
            self.originals.append((block, block.forward))
            block._trace_layer, block._trace_collector = lid, collector
            block.forward = types.MethodType(forward, block)
            def observe_shared(module, args, layer=lid):
                collector.shared_input(layer, args[0].shape[0])
            self.handles.append(block.shared_expert.register_forward_pre_hook(observe_shared))
            if collector.audit:
                for eid, expert in enumerate(block.experts):
                    def observe(module, args, layer=lid, expert_id=eid):
                        collector.expert_input(layer, expert_id, args[0].shape[0])
                    self.handles.append(expert.register_forward_pre_hook(observe))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for block, original in self.originals:
            block.forward = original
            del block._trace_layer, block._trace_collector
        self.originals.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

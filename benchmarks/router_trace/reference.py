"""Pilot-only independent observation of the UNMODIFIED upstream Python forward.

Reads actual local variables via sys.settrace, never recomputes TopK. Expensive
line tracing and tensor witnesses are excluded from all performance runs.
"""
from contextlib import contextmanager
import inspect
import sys
import torch

from .adapter import instrumented_forward, inventory
from .common import require
from transformers.models.qwen2_moe import modeling_qwen2_moe as upstream


@contextmanager
def observe_original(model, collector):
    instrumented_forward()  # exact version/source guard, without installing adapter
    method = upstream.Qwen2MoeSparseMoeBlock.forward
    source, first = inspect.getsourcelines(method)
    capture_line = first + next(i for i, line in enumerate(source) if 'expert_mask = torch.nn.functional.one_hot(' in line)
    witness_line = first + next(i for i, line in enumerate(source) if 'current_state = hidden_states[None, top_x]' in line)
    layers = {id(model.model.layers[s['layer_id']].mlp): s['layer_id'] for s in inventory(model)}
    handles = []
    for block_id, lid in layers.items():
        block = model.model.layers[lid].mlp
        handles.append(block.shared_expert.register_forward_pre_hook(
            lambda module, args, layer=lid: collector.shared_input(layer, args[0].shape[0])))
        for eid, expert in enumerate(block.experts):
            handles.append(expert.register_forward_pre_hook(
                lambda module, args, layer=lid, expert_id=eid: collector.expert_input(layer, expert_id, args[0].shape[0])))
    def trace(frame, event, arg):
        if frame.f_code is not method.__code__:
            return None
        if event == 'line' and collector.context is not None:
            local = frame.f_locals
            lid = layers[id(local['self'])]
            if frame.f_lineno == capture_line:
                collector.capture(lid, local['selected_experts'], local['routing_weights'],
                                  local['batch_size'], local['sequence_length'])
            elif frame.f_lineno == witness_line:
                collector.witness(lid, local['expert_idx'], local['top_x'], local['idx'])
        return trace
    previous = sys.gettrace()
    require(previous is None, 'Pilot reference cannot replace an existing Python tracer')
    try:
        sys.settrace(trace)
        yield
    finally:
        sys.settrace(previous)
        for h in handles:
            h.remove()


class ReferenceObserver:
    """Independent diagnostic sink, not the production Collector implementation."""
    def __init__(self):
        self.context = None
        self.records = {}
        self.materialize_metrics = dict(bulk_transfer_and_list_wall_ns=0, row_construction_wall_ns=0)

    @contextmanager
    def decode(self, context):
        require(self.context is None, "nested reference context")
        self.context = context
        try:
            yield
        finally:
            self.context = None

    def capture(self, layer, ids, weights, batch, seq):
        c = self.context
        require(seq == 1 and batch == len(c.request_ids), "reference shape mismatch")
        key = (c.step, layer)
        require(key not in self.records, "duplicate reference layer")
        self.records[key] = dict(context=c, ids=ids.detach().clone(), weights=weights.detach().clone(),
                                 dispatch=[], counts={}, shared=None)

    def witness(self, layer, expert, rows, slots):
        if self.context is not None:
            self.records[self.context.step, layer]['dispatch'].append((expert, rows.detach().clone(), slots.detach().clone()))

    def expert_input(self, layer, expert, rows):
        if self.context is not None:
            self.records[self.context.step, layer]['counts'][expert] = rows

    def shared_input(self, layer, rows):
        if self.context is not None:
            self.records[self.context.step, layer]['shared'] = rows

    def materialize(self):
        raw, shared, witness = [], [], []
        for (step, lid), record in self.records.items():
            c = record['context']
            ids = record['ids'].cpu().tolist()
            weights = record['weights'].float().cpu().tolist()
            require(record['shared'] == len(c.request_ids), 'reference shared count mismatch')
            for row, rid in enumerate(c.request_ids):
                if not c.valid[row]:
                    continue
                base = dict(decode_step=step, layer_id=lid, request_id=rid,
                            token_id=c.token_ids[row], token_position=c.positions[row],
                            active_batch_size=sum(c.valid), terminal_probe=c.terminal_probe,
                            after_eos=c.after_eos[row], forward_id=c.forward_id)
                raw.extend(dict(base, expert_kind='routed', expert_id=expert, route_slot=slot,
                                routing_weight=weights[row][slot]) for slot, expert in enumerate(ids[row]))
                shared.append(dict(base, expert_kind='shared', expert_id=0, route_slot=None, routing_weight=None))
            for expert, rows, slots in record['dispatch']:
                row_values, slot_values = rows.cpu().tolist(), slots.cpu().tolist()
                require(record['counts'][expert] == len(row_values), 'reference expert row count mismatch')
                for row, slot in zip(row_values, slot_values):
                    require(ids[row][slot] == expert, 'reference actual dispatch mismatch')
                    if c.valid[row]:
                        witness.append(dict(decode_step=step, layer_id=lid, request_id=c.request_ids[row],
                                            route_slot=slot, expert_id=expert, expert_input_rows=len(row_values)))
        return raw, shared, witness

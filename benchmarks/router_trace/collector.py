"""Bounded device-side observations; transfer once per batch, not per expert."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import time

from .common import require


@dataclass(frozen=True)
class DecodeContext:
    step: int
    forward_id: int
    request_ids: tuple[str, ...]
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    after_eos: tuple[bool, ...]
    terminal_probe: bool
    valid: tuple[bool, ...]


class Collector:
    def __init__(self, enabled: bool = True, audit: bool = False,
                 max_bytes: int = 64 * 1024**2):
        self.enabled, self.audit, self.max_bytes = enabled, audit, max_bytes
        self.context: DecodeContext | None = None
        self.records: list[dict] = []
        self.bytes = 0
        self.materialize_metrics = dict(bulk_transfer_and_list_wall_ns=0, row_construction_wall_ns=0)
        self._keys: set[tuple[int, int]] = set()
        self._current: dict[int, dict] = {}

    @contextmanager
    def decode(self, context: DecodeContext):
        require(self.context is None, "nested capture context")
        sizes = {len(context.request_ids), len(context.token_ids), len(context.positions),
                 len(context.valid), len(context.after_eos)}
        require(len(sizes) == 1 and context.step > 0, "invalid Decode context")
        self.context = context
        try:
            yield
        finally:
            self.context = None
            self._current.clear()

    def _copy(self, tensor: torch.Tensor) -> torch.Tensor:
        size = tensor.numel() * tensor.element_size()
        require(self.bytes + size <= self.max_bytes, "trace buffer limit; no records dropped")
        self.bytes += size
        return tensor.detach().clone()

    def capture(self, layer: int, experts, weights, batch: int, seq: int):
        if not self.enabled or self.context is None:
            return
        c = self.context
        require(seq == 1 and batch == len(c.request_ids), "capture is Decode-only, q_len must be 1")
        require((c.step, layer) not in self._keys, "duplicate layer/step capture")
        self._keys.add((c.step, layer))
        record = dict(context=c, layer=layer, ids=self._copy(experts),
                      weights=self._copy(weights), witness=[], input_rows={}, shared_rows=None)
        self.records.append(record)
        self._current[layer] = record

    def witness(self, layer: int, expert: int, rows, slots):
        if self.enabled and self.audit and self.context is not None:
            triple = torch.stack((rows, slots, torch.full_like(rows, expert)), dim=1)
            self._current[layer]["witness"].append(self._copy(triple))

    def expert_input(self, layer: int, expert: int, rows: int):
        if self.enabled and self.audit and self.context is not None:
            counts = self._current[layer]["input_rows"]
            require(expert not in counts, "expert called twice in this forward")
            counts[expert] = rows

    def shared_input(self, layer: int, rows: int):
        if self.enabled and self.context is not None:
            record = self._current[layer]
            require(record["shared_rows"] is None, "shared expert executed twice")
            record["shared_rows"] = rows

    def materialize(self) -> tuple[list[dict], list[dict], list[dict]]:
        """Two bulk route transfers plus an optional bulk witness transfer.

        All hidden-state computations have finished. Weight conversion to FP32
        preserves the *post-cast* execution value, without renormalizing it.
        """
        if not self.records:
            return [], [], []
        transfer_started = time.perf_counter_ns()
        ids = torch.cat([r["ids"].reshape(-1) for r in self.records]).cpu().tolist()
        weights = torch.cat([r["weights"].reshape(-1).float() for r in self.records]).cpu().tolist()
        witnesses = [w for r in self.records for w in r["witness"]]
        witness_values = torch.cat(witnesses).cpu().tolist() if witnesses else []
        construction_started = time.perf_counter_ns()
        self.materialize_metrics["bulk_transfer_and_list_wall_ns"] = construction_started-transfer_started
        raw, shared, audit = [], [], []
        offset = woffset = 0
        for r in self.records:
            c, layer = r["context"], r["layer"]
            require(r["shared_rows"] == len(c.request_ids), "shared expert did not receive all input rows")
            k = r["ids"].shape[1]
            expected = set()
            counts = {}
            for row, request in enumerate(c.request_ids):
                base = dict(decode_step=c.step, layer_id=layer, request_id=request,
                            token_id=c.token_ids[row], token_position=c.positions[row],
                            active_batch_size=sum(c.valid), terminal_probe=c.terminal_probe,
                            after_eos=c.after_eos[row], forward_id=c.forward_id)
                for slot in range(k):
                    expert = ids[offset + row*k + slot]
                    expected.add((row, slot, expert))
                    counts[expert] = counts.get(expert, 0) + 1
                    if c.valid[row]:
                        raw.append(dict(base, expert_kind="routed", expert_id=expert,
                                        route_slot=slot, routing_weight=weights[offset + row*k + slot]))
                if c.valid[row]:
                    shared.append(dict(base, expert_kind="shared", expert_id=0,
                                       route_slot=None, routing_weight=None))
            if self.audit:
                n = sum(w.shape[0] for w in r["witness"])
                actual = witness_values[woffset:woffset+n]
                require(len(actual) == len(expected) and set(map(tuple, actual)) == expected,
                        "dispatch witness differs from actual selected_experts")
                require(all(rows == counts.get(e, 0) for e, rows in r["input_rows"].items())
                        and set(counts) <= set(r["input_rows"]), "expert input row counts disagree")
                for row, slot, expert in actual:
                    if c.valid[row]:
                        audit.append(dict(decode_step=c.step, layer_id=layer,
                                          request_id=c.request_ids[row], route_slot=slot,
                                          expert_id=expert, expert_input_rows=r["input_rows"][expert]))
                woffset += n
            offset += r["ids"].numel()
        self.materialize_metrics["row_construction_wall_ns"] = time.perf_counter_ns()-construction_started
        return raw, shared, audit

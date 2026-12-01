"""Explicit Prefill -> sample y1 -> consume yt -> sample y(t+1) state machine."""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Callable

import torch
from transformers.cache_utils import DynamicCache

from .collector import Collector, DecodeContext
from .common import require


@dataclass(frozen=True)
class DecodeOptions:
    output_tokens: int = 128
    terminal_probe: bool = True
    mode: str = "fixed_active"
    prefill_chunk: int = 256
    eos_ids: tuple[int, ...] = (151643, 151645)


@torch.inference_mode()
def run_decode(model, prompts: list[dict], collector: Collector, options: DecodeOptions,
               sampler: Callable | None = None) -> dict:
    require(not model.training, "model must be eval()")
    require(options.mode in ("fixed_active", "natural_eos"), "unknown EOS mode")
    require(options.output_tokens > 0 and options.prefill_chunk > 0, "invalid lengths")
    require("num_logits_to_keep" in inspect.signature(model.forward).parameters,
            "model lacks verified last-token-logits API")
    require(prompts and len({p["request_id"] for p in prompts}) == len(prompts), "request IDs must be unique")
    device = next(model.parameters()).device
    width = max(len(p["input_ids"]) for p in prompts)
    pad = model.config.pad_token_id
    if pad is None:
        # The pinned checkpoint specifies padding in generation_config.json,
        # not config.json. Do not mutate the architecture config to fill it.
        pad = model.generation_config.pad_token_id
    require(pad is not None, "explicit pad_token_id required")
    padded, masks, lengths = [], [], []
    for p in prompts:
        ids = p["input_ids"]
        mask = p.get("attention_mask", [1]*len(ids))
        require(len(ids) == len(mask) and len(ids) > 0, "bad prompt shape")
        require(all(type(x) is int and 0 <= x < model.config.vocab_size for x in ids), "invalid prompt token")
        require(all(type(x) is int and x in (0, 1) for x in mask) and
                0 < sum(mask) and mask == sorted(mask), "only nonempty left-padded prompts supported")
        padding = width - len(ids)
        padded.append([pad]*padding + ids)
        masks.append([0]*padding + mask)
        lengths.append(sum(mask))
    require(width + options.output_tokens <= model.config.max_position_embeddings, "context exceeds model limit")
    ids = torch.tensor(padded, device=device)
    attention = torch.tensor(masks, device=device)
    positions = attention.cumsum(-1).sub(1).clamp_min(0)
    cache = DynamicCache()
    steps, tokens = [], []
    generated = [[] for _ in prompts]
    first_eos = [None]*len(prompts)
    calls = 0
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def phase_memory():
        if device.type != "cuda":
            return None
        return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    allocated_bytes_at_end=torch.cuda.memory_allocated(device),
                    inactive_split_bytes=torch.cuda.memory_stats(device).get("inactive_split_bytes.all.current", 0))
    def reset_peak():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    def kv_bytes():
        return sum(t.numel()*t.element_size() for t in cache.key_cache+cache.value_cache)
    synchronize()
    reset_peak()
    memory_phases = {}
    start = time.perf_counter_ns()
    # No collector context is active for ANY Prefill chunk, including q_len=1.
    require(collector.context is None, "Prefill started inside a Decode context")
    for begin in range(0, width, options.prefill_chunk):
        end = min(begin + options.prefill_chunk, width)
        output = model(input_ids=ids[:, begin:end], attention_mask=attention[:, :end],
                       position_ids=positions[:, begin:end], past_key_values=cache,
                       cache_position=torch.arange(begin, end, device=device), use_cache=True,
                       num_logits_to_keep=1, output_router_logits=False,
                       output_attentions=False, output_hidden_states=False, return_dict=True)
        require(output.logits.shape[:2] == (len(prompts), 1), "full-sequence logits returned")
        cache = output.past_key_values
        calls += 1

    active = list(range(len(prompts)))

    def sample(logits, step):
        result = logits[:, -1].argmax(-1) if sampler is None else sampler(logits[:, -1], step, active)
        require(result.shape == (len(active),), "sampler output shape mismatch")
        values = result.detach().cpu().tolist()  # one autoregressive decision per step
        require(all(type(v) is int and 0 <= v < model.config.vocab_size for v in values), "invalid sampled token")
        for row, token in zip(active, values):
            generated[row].append(token)
            if token in options.eos_ids and first_eos[row] is None:
                first_eos[row] = len(generated[row])
        return values

    next_tokens = sample(output.logits, 0)
    del output
    prefill = dict(forward_count=calls, padded_width=width, valid_lengths=lengths,
                   chunk_size=options.prefill_chunk, num_logits_to_keep=1,
                   wall_time_ns=time.perf_counter_ns()-start)
    synchronize()
    memory_phases["prefill"] = phase_memory()
    prefill["forward_type"] = "prefill"
    prefill["kv_cache_bytes"] = kv_bytes()
    reset_peak()
    normal_wall_ns, probe_wall_ns = 0, 0
    probe_started = None
    budget = options.output_tokens if options.terminal_probe else options.output_tokens-1
    decode_started = time.perf_counter_ns()
    for step in range(1, budget+1):
        if options.mode == "natural_eos":
            keep = [j for j, token in enumerate(next_tokens) if token not in options.eos_ids]
            if not keep:
                break
            if len(keep) != len(active):
                selection = torch.tensor(keep, dtype=torch.long, device=device)
                require(hasattr(cache, "batch_select_indices"), "cache cannot compact active batch")
                cache.batch_select_indices(selection)
                attention = attention.index_select(0, selection)
                active = [active[j] for j in keep]
                next_tokens = [next_tokens[j] for j in keep]
        terminal = step == options.output_tokens
        if terminal:
            synchronize()
            normal_wall_ns = time.perf_counter_ns()-decode_started
            memory_phases["normal_decode"] = phase_memory()
            reset_peak()
            probe_started = time.perf_counter_ns()
        before = int(cache.get_seq_length())
        input_ids = torch.tensor(next_tokens, device=device).unsqueeze(1)
        attention = torch.cat((attention, torch.ones((len(active), 1), device=device, dtype=attention.dtype)), -1)
        pos = [lengths[i]+step-1 for i in active]
        calls += 1
        c = DecodeContext(step, calls, tuple(prompts[i]["request_id"] for i in active),
                          tuple(next_tokens), tuple(pos),
                          tuple(first_eos[i] is not None and step > first_eos[i] for i in active),
                          terminal, (True,)*len(active))
        start = time.perf_counter_ns()
        with collector.decode(c):
            output = model(input_ids=input_ids, attention_mask=attention,
                           position_ids=torch.tensor(pos, device=device).unsqueeze(1),
                           past_key_values=cache, cache_position=torch.tensor([before], device=device),
                           use_cache=True, num_logits_to_keep=1, output_router_logits=False,
                           output_attentions=False, output_hidden_states=False, return_dict=True)
        require(output.logits.shape[:2] == (len(active), 1), "Decode logits shape mismatch")
        cache = output.past_key_values
        outputs = [None]*len(active) if terminal else sample(output.logits, step)
        # Do not sample y129 in the terminal probe.
        steps.append(dict(decode_step=step, forward_id=calls, phase="decode", input_seq_len=1,
                          initial_batch_size=len(prompts), active_batch_size=len(active),
                          active_request_ids=list(c.request_ids), terminal_probe=terminal,
                          cache_length_before=before, cache_length_after=int(cache.get_seq_length()),
                          forward_wall_time_ns=time.perf_counter_ns()-start))
        for j, row in enumerate(active):
            tokens.append(dict(request_id=prompts[row]["request_id"], decode_step=step,
                               input_token_id=next_tokens[j], token_position=pos[j],
                               output_token_id=outputs[j], terminal_probe=terminal,
                               is_eos_output=outputs[j] in options.eos_ids, after_eos=c.after_eos[j]))
        next_tokens = outputs
        del output
    synchronize()
    finished = time.perf_counter_ns()
    decode_wall_ns = finished-decode_started
    if probe_started is not None:
        probe_wall_ns = finished-probe_started
        memory_phases["terminal_probe"] = phase_memory()
    else:
        normal_wall_ns = decode_wall_ns
        memory_phases["normal_decode"] = phase_memory()
    final_kv_bytes = kv_bytes()
    requests = []
    for i, p in enumerate(prompts):
        requests.append(dict(request_id=p["request_id"], prompt_id=p["prompt_id"],
                             source=p.get("source", "unspecified"), prompt_length=lengths[i],
                             initial_batch_size=len(prompts), prefill_first_output_token_id=generated[i][0],
                             generated_token_ids=generated[i], generated_token_count=len(generated[i]),
                             first_eos_position=first_eos[i],
                             decode_forward_count=sum(t["request_id"] == p["request_id"] for t in tokens),
                             stop_reason="eos" if options.mode == "natural_eos" and first_eos[i] else "length"))
    capture_started = time.perf_counter_ns()
    raw, shared, witness = collector.materialize()
    timings = dict(prefill_and_first_sample_wall_ns=prefill["wall_time_ns"],
                   decode_and_sampling_wall_ns=decode_wall_ns,
                   normal_decode_and_sampling_wall_ns=normal_wall_ns,
                   terminal_probe_wall_ns=probe_wall_ns,
                   trace_materialize_wall_ns=time.perf_counter_ns()-capture_started,
                   **collector.materialize_metrics,
                   clock="perf_counter_ns; CUDA synchronized at phase boundaries; includes Python and sampling")
    return dict(raw=raw, shared=shared, witness=witness, steps=steps, tokens=tokens,
                requests=requests, prefill=prefill, timings=timings,
                memory_phases=memory_phases, final_kv_cache_bytes=final_kv_bytes,
                forward_types=[dict(forward_id=i+1, forward_type="prefill") for i in range(prefill["forward_count"])]+
                              [dict(forward_id=x["forward_id"], decode_step=x["decode_step"],
                                    forward_type="terminal_probe" if x["terminal_probe"] else "normal_decode") for x in steps])

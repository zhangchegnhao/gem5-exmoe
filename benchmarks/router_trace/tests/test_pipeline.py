from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.router_trace.adapter import Adapter, inventory, instrumented_forward
from benchmarks.router_trace.artifacts import (aggregate, identify, validate_data, write_batch,
                                              validate_batch, replay_expert, tensor_from_aggregate)
from benchmarks.router_trace.collector import Collector, DecodeContext
from benchmarks.router_trace.common import SCHEMA_VERSION, ROOT, read_json, write_json
from benchmarks.router_trace.decode import DecodeOptions, run_decode
from benchmarks.router_trace.models import mock_model, seed_all
from benchmarks.router_trace.inputs import load_config, load_prompts, plan_batches


def prompts(batch=1, padding=False):
    result = []
    for i in range(batch):
        ids = [i+1, 2, 3, 4, 5, 6, 7]
        mask = [1]*7
        if padding and i % 2:
            ids[:2], mask[:2] = [0, 0], [0, 0]
        result.append(dict(request_id=f"r{i}", prompt_id=f"p{i}", input_ids=ids,
                           attention_mask=mask, source="synthetic"))
    return result


def manifest(model, options, batch, enabled=True, audit=True):
    return dict(schema_version=SCHEMA_VERSION, experiment_id="unit", repeat_id=0,
                mode=options.mode, batch_id="b0", initial_batch_size=batch,
                route_origin="actual_dispatch", model_origin="synthetic_random_qwen",
                inventory=inventory(model), decode_options=asdict(options),
                vocab_size=model.config.vocab_size, trace_enabled=enabled, audit=audit)


def execute(batch=1, options=None, padding=False, layers=3, experts=8, enabled=True,
            sampler=None, mlp_only_layers=None):
    seed_all(123)
    model = mock_model(layers=layers, experts=experts, mlp_only_layers=mlp_only_layers)
    c = Collector(enabled=enabled, audit=True)
    o = options or DecodeOptions(5, True, prefill_chunk=3, eos_ids=(0,))
    m = manifest(model, o, batch, enabled)
    with Adapter(model, c) as a:
        d = run_decode(model, prompts(batch, padding), c, o, sampler=sampler)
        delta = a.patch
    identify(d, m)
    d["aggregate"], d["shared_load"] = aggregate(d, m) if enabled else ([], [])
    return d, m, delta


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_forward_exact_equivalence_and_restore(self):
        for dtype in (torch.float32, torch.bfloat16):
            seed_all(18)
            model = mock_model(dtype=dtype)
            before = {k: v.clone() for k, v in model.state_dict().items()}
            ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
            with torch.inference_mode():
                reference = model(ids, use_cache=False, output_router_logits=True).logits
                for enabled in (True, False):
                    collector = Collector(enabled=enabled, audit=True)
                    with Adapter(model, collector):
                        result = model(ids, use_cache=False, output_router_logits=True).logits
                        torch.testing.assert_close(result, reference, atol=0, rtol=0)
                        self.assertEqual(collector.records, [])  # Prefill has no context
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, before[key], atol=0, rtol=0)
            self.assertFalse(hasattr(model.model.layers[0].mlp, "_trace_collector"))

    def test_decode_enabled_disabled_identical_tokens(self):
        on, m, _ = execute(batch=4, padding=True)
        off, off_m, _ = execute(batch=4, padding=True, enabled=False)
        self.assertEqual(on["requests"], off["requests"])
        self.assertEqual(on["tokens"], off["tokens"])
        self.assertTrue(validate_data(on, m)["passed"])
        self.assertEqual(validate_data(off, off_m)["scope"], "generation_only_trace_disabled")

    def test_active_tap_exact_logits_on_cpu_float32_and_bf16(self):
        from benchmarks.router_trace.pilot import verify_equivalence
        for dtype in (torch.float32, torch.bfloat16):
            seed_all(28)
            model = mock_model(dtype=dtype)
            report = verify_equivalence(model, prompts(4, True), DecodeOptions(4, True, prefill_chunk=3, eos_ids=(0,)))
            self.assertTrue(report["passed"])
            self.assertEqual(report["audited_raw_rows"], 4*4*3*4)

    def test_prepare_manifest_reproducible_packing(self):
        from benchmarks.router_trace.prepare_prompts import prepare
        class TinyTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [1+ord(c)%60 for c in text]
        records = [dict(id=f"doc{i}", source=source, text="abcde"*30,
                        source_revision="pinned-fixture", license="test")
                   for source in ("news", "code", "math", "wiki") for i in range(2)]
        result = prepare(records, TinyTokenizer(), length=16, per_source=4, cohort_size=8)
        self.assertEqual(result, prepare(list(reversed(records)), TinyTokenizer(), length=16, per_source=4, cohort_size=8))
        self.assertEqual(len(result), 16)
        self.assertTrue(all(len(r["input_ids"]) == sum(r["attention_mask"]) == 16 for r in result))
        self.assertEqual(len({r["prompt_id"] for r in result}), 16)

    def test_bs1_zero_experts_and_shared(self):
        d, m, _ = execute()
        self.assertTrue(validate_data(d, m)["passed"])
        self.assertEqual(sum(r["token_load"] == 0 for r in d["aggregate"]), 5*3*4)
        self.assertTrue(all(r["expert_id"] == 0 for r in d["shared"]))
        self.assertEqual(len(d["shared"]), 5*3)
        # Qwen norm_topk_prob=False: execution weights must NOT be normalized.
        first = [r["routing_weight"] for r in d["raw"] if r["decode_step"] == 1 and r["layer_id"] == 0]
        self.assertLess(sum(first), 0.9)

    def test_bs4_padding_prefill_tail_one_is_not_decode(self):
        d, m, _ = execute(batch=4, padding=True)
        self.assertTrue(validate_data(d, m)["passed"])
        self.assertEqual(d["prefill"]["forward_count"], 3)  # 3+3+1
        self.assertEqual(len(d["raw"]), 4*5*3*4)
        self.assertTrue(all(s["forward_id"] >= 4 for s in d["steps"]))
        first = {t["request_id"]: t["token_position"] for t in d["tokens"] if t["decode_step"] == 1}
        self.assertEqual(first, {"r0": 7, "r1": 5, "r2": 7, "r3": 5})

    def test_128_outputs_127_vs_128_forwards(self):
        for terminal, expected in ((False, 127), (True, 128)):
            o = DecodeOptions(128, terminal, prefill_chunk=3, eos_ids=(0,))
            d, m, _ = execute(options=o, layers=1, experts=4)
            self.assertTrue(validate_data(d, m)["passed"])
            self.assertEqual(len(d["steps"]), expected)
            self.assertEqual(len(d["requests"][0]["generated_token_ids"]), 128)
            self.assertEqual(sum(t["terminal_probe"] for t in d["tokens"]), int(terminal))
            if terminal:
                self.assertIsNone(d["tokens"][-1]["output_token_id"])

    def test_output_budget_one(self):
        for probe, count in ((False, 0), (True, 1)):
            d, m, _ = execute(options=DecodeOptions(1, probe, prefill_chunk=3, eos_ids=(0,)))
            self.assertTrue(validate_data(d, m)["passed"])
            self.assertEqual(len(d["steps"]), count)

    def test_natural_eos_compacts_requests_and_cache(self):
        def sampling(logits, step, active):
            return torch.tensor([0 if step >= rid else 9 for rid in active], device=logits.device)
        o = DecodeOptions(5, True, "natural_eos", 3, (0,))
        d, m, _ = execute(batch=4, options=o, padding=True, sampler=sampling)
        self.assertTrue(validate_data(d, m)["passed"])
        self.assertEqual([s["active_batch_size"] for s in d["steps"]], [3, 2, 1])
        self.assertEqual([r["generated_token_count"] for r in d["requests"]], [1, 2, 3, 4])
        self.assertFalse(any(s["terminal_probe"] for s in d["steps"]))

    def test_eos_at_length_cap_excludes_only_ended_request_from_probe(self):
        def sampling(logits, step, active):
            return torch.tensor([0 if rid == 0 and step == 3 else 9 for rid in active])
        d, m, _ = execute(batch=4, options=DecodeOptions(4, True, "natural_eos", 3, (0,)), sampler=sampling)
        self.assertTrue(validate_data(d, m)["passed"])
        self.assertEqual([s["active_batch_size"] for s in d["steps"]], [4, 4, 4, 3])
        self.assertEqual(d["requests"][0]["decode_forward_count"], 3)

    def test_all_prefill_eos_empty_parquet_and_tensor(self):
        def sampling(logits, step, active):
            return torch.zeros(len(active), dtype=torch.long)
        d, m, delta = execute(batch=4, options=DecodeOptions(4, True, "natural_eos", 3, (0,)), sampler=sampling)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write_batch(p, d, m, delta)
            self.assertTrue(validate_batch(p)["passed"])
            self.assertEqual(replay_expert(p, 0, 0), [])

    def test_fixed_eos_is_valid_even_when_equal_pad(self):
        def sampling(logits, step, active):
            return torch.zeros(len(active), dtype=torch.long)
        d, m, _ = execute(batch=4, sampler=sampling)
        self.assertTrue(validate_data(d, m)["passed"])
        self.assertEqual(len(d["raw"]), 4*5*3*4)
        self.assertTrue(all(r["token_id"] == 0 for r in d["raw"]))
        self.assertTrue(all(r["after_eos"] for r in d["raw"] if r["decode_step"] > 1))

    def test_generation_config_padding_fallback(self):
        model = mock_model()
        model.config.pad_token_id = None
        model.generation_config.pad_token_id = 0
        result = run_decode(model, prompts(4, True), Collector(False), DecodeOptions(2, True, prefill_chunk=3, eos_ids=(0,)))
        self.assertEqual(len(result["tokens"]), 8)
        self.assertIsNone(model.config.pad_token_id)

    def test_compacted_cache_matches_independent_request_logits(self):
        seed_all(37)
        model = mock_model()
        batch_seen = {}
        def batch_sample(logits, step, active):
            for j, rid in enumerate(active):
                batch_seen[step, rid] = logits[j].clone()
            return torch.tensor([0 if step >= rid else 9 for rid in active])
        o = DecodeOptions(5, True, "natural_eos", 3, (0,))
        run_decode(model, prompts(4, True), Collector(False), o, sampler=batch_sample)
        for rid in range(4):
            def single_sample(logits, step, active):
                torch.testing.assert_close(logits[0], batch_seen[step, rid], atol=1e-6, rtol=1e-5)
                return torch.tensor([0 if step >= rid else 9])
            run_decode(model, [prompts(4, True)[rid]], Collector(False), o, sampler=single_sample)

    def test_physical_layer_mapping_not_assumed_dense(self):
        d, m, _ = execute(layers=4, mlp_only_layers=[1, 3])
        self.assertTrue(validate_data(d, m)["passed"])
        a = tensor_from_aggregate(d["aggregate"], d["steps"], m)
        self.assertEqual(a["layer_ids"].tolist(), [0, 2])
        self.assertEqual(a["load"].shape, (5, 2, 8))

    def test_full_24_layer_60_expert_inventory_without_full_weights(self):
        d, m, _ = execute(layers=24, experts=60, options=DecodeOptions(2, True, prefill_chunk=7, eos_ids=(0,)))
        self.assertTrue(validate_data(d, m)["passed"])
        self.assertEqual(len(d["aggregate"]), 2*24*60)
        corrupt = deepcopy(d)
        corrupt["raw"] = [r for r in corrupt["raw"] if r["layer_id"] != 23]
        with self.assertRaises(ValueError):
            validate_data(corrupt, m)

    def test_parquet_npz_roundtrip_and_independent_replay(self):
        d, m, delta = execute(batch=4, padding=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            write_batch(p, d, m, delta)
            validate_batch(p)
            series = replay_expert(p, 2, 0)
            expected = [sum(r["expert_id"] == 0 and r["layer_id"] == 2 and r["decode_step"] == t for r in d["raw"]) for t in range(1, 6)]
            self.assertEqual([r["token_load"] for r in series], expected)
            with self.assertRaises(ValueError):
                validate_batch(p, require_checkpoint=True)
            raw = p/"traces/raw_routes/part-00000.parquet"
            raw.write_bytes(raw.read_bytes()[:-20])
            with self.assertRaises(ValueError):
                validate_batch(p)

    def test_validator_rejects_semantic_corruptions(self):
        d, m, _ = execute(batch=4)
        changes = [
            lambda x: x["raw"].pop(),
            lambda x: x["raw"].append(dict(x["raw"][0])),
            lambda x: x["raw"][1].update(expert_id=x["raw"][0]["expert_id"]),
            lambda x: x["raw"][0].update(expert_id=60),
            lambda x: x["raw"][0].update(token_id=63),
            lambda x: x["raw"][0].update(batch_id="other"),
            lambda x: x["raw"][0].update(repeat_id=1),
            lambda x: x["raw"][0].update(decode_step=0),
            lambda x: x["raw"][0].update(routing_weight=float("nan")),
            lambda x: x["shared"][0].update(expert_id=60),
            lambda x: x["aggregate"].pop(),
            lambda x: x["aggregate"][0].update(token_load=99),
            lambda x: x["steps"][0].update(phase="prefill"),
            lambda x: x["steps"][0].update(active_batch_size=3),
            lambda x: x["tokens"][-1].update(output_token_id=1),
            lambda x: x["steps"][-1].update(terminal_probe=False),
            lambda x: x["witness"][0].update(expert_input_rows=99),
        ]
        for change in changes:
            with self.subTest(change=changes.index(change)):
                broken = deepcopy(d)
                change(broken)
                with self.assertRaises(ValueError):
                    validate_data(broken, m)

    def test_guard_and_buffer_overflow(self):
        with patch("benchmarks.router_trace.adapter.UPSTREAM_SHA256", "bad"):
            with self.assertRaises(ValueError):
                instrumented_forward()
        c = Collector(max_bytes=1)
        context = DecodeContext(1, 1, ("r",), (1,), (7,), (False,), False, (True,))
        with c.decode(context):
            with self.assertRaises(ValueError):
                c.capture(0, torch.tensor([[1, 2, 3, 4]]), torch.ones(1, 4), 1, 1)

    def test_repeated_runs_exact_integer_routes(self):
        d1, _, _ = execute(batch=4)
        d2, _, _ = execute(batch=4)
        for name in ("raw", "shared", "tokens", "requests", "aggregate"):
            self.assertEqual(d1[name], d2[name])

    def test_prefill_last_logits_only_and_chunked_reference(self):
        seed_all(19)
        model = mock_model()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
        with torch.inference_mode():
            full = model(ids, use_cache=False).logits[:, -1:]
            last = model(ids, use_cache=False, num_logits_to_keep=1).logits
        self.assertEqual(last.shape, (1, 1, 64))
        torch.testing.assert_close(full, last)
        observed = []
        def sampling(logits, step, active):
            if step == 0:
                observed.append(logits.clone())
            return logits.argmax(-1)
        c = Collector(False)
        run_decode(model, prompts(), c, DecodeOptions(1, False, prefill_chunk=3, eos_ids=(0,)), sampler=sampling)
        torch.testing.assert_close(observed[0], full[:, 0], atol=1e-6, rtol=1e-5)

    def test_2048_prompt_128_output_and_bs64_last_logits_on_tiny_model(self):
        for batch, outputs in ((1, 128), (64, 2)):
            seed_all(52)
            model = mock_model(layers=1, experts=4)
            ps = [dict(request_id=f"r{i}", prompt_id=f"p{i}", source="synthetic",
                       input_ids=[1+(j%60) for j in range(2048)]) for i in range(batch)]
            options = DecodeOptions(outputs, True, prefill_chunk=256, eos_ids=(0,))
            collector = Collector(audit=True)
            shapes = []
            h = model.register_forward_hook(lambda module, args, output: shapes.append(tuple(output.logits.shape)))
            with Adapter(model, collector):
                data = run_decode(model, ps, collector, options)
            h.remove()
            m = manifest(model, options, batch)
            identify(data, m)
            data["aggregate"], data["shared_load"] = aggregate(data, m)
            self.assertTrue(validate_data(data, m)["passed"])
            self.assertEqual(data["prefill"]["forward_count"], 8)
            self.assertTrue(all(shape == (batch, 1, 64) for shape in shapes))
            self.assertEqual(data["steps"][-1]["cache_length_after"], 2048+outputs)

    def test_existing_normalization_option_is_preserved(self):
        seed_all(58)
        model = mock_model(layers=1)
        block = model.model.layers[0].mlp
        block.norm_topk_prob = True  # exercise upstream optional behavior, not real checkpoint config
        collector = Collector(audit=True)
        with Adapter(model, collector):
            data = run_decode(model, prompts(), collector, DecodeOptions(2, True, prefill_chunk=7, eos_ids=(0,)))
        for step in (1, 2):
            self.assertAlmostEqual(sum(r["routing_weight"] for r in data["raw"] if r["decode_step"] == step), 1.0, places=6)

    def test_matrix_partition_no_cross_batch_steps(self):
        c = load_config(ROOT/"configs/mock.json")
        p = load_prompts(ROOT/"configs/mock_prompts.json", c)
        plan = plan_batches(c, p)
        self.assertEqual(len(plan), 5)
        self.assertEqual(len({(b["repeat_id"], b["batch_id"]) for b in plan}), 5)
        for b in (1, 4):
            self.assertEqual(sorted(i for group in plan if group["batch_size"] == b for i in group["prompt_indices"]), list(range(4)))

    def test_cli_failure_resume_and_backup(self):
        from benchmarks.router_trace.cli import run_matrix
        from benchmarks.router_trace.server import backup_run
        import benchmarks.router_trace.decode as decode_module
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            args = argparse.Namespace(config=ROOT/"configs/mock.json", prompts=ROOT/"configs/mock_prompts.json",
                                      out=out, dry_run=False, resume=False, model_dir=None)
            original = decode_module.run_decode
            calls = 0
            def fail_second(*a, **kw):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("intentional recovery test")
                return original(*a, **kw)
            with patch.object(decode_module, "run_decode", side_effect=fail_second):
                with self.assertRaises(RuntimeError):
                    run_matrix(args)
            self.assertEqual(len(list(out.rglob("COMMITTED.json"))), 1)
            failed = [p for p in out.rglob("manifest.json") if read_json(p)["status"] == "failed"]
            self.assertEqual(len(failed), 1)
            saved = failed[0].read_bytes()
            args.resume = True
            run_matrix(args)
            self.assertEqual(len(list(out.rglob("COMMITTED.json"))), 5)
            self.assertEqual(failed[0].read_bytes(), saved)
            run_matrix(args)  # Already complete: validates without model loading.
            receipt = backup_run(out, Path(tmp)/"backup")
            self.assertTrue(receipt["verified"])
            with self.assertRaises(ValueError):
                backup_run(out, Path(tmp)/"backup")
            args.resume = False
            with self.assertRaises(FileExistsError):
                run_matrix(args)


if __name__ == "__main__":
    unittest.main()

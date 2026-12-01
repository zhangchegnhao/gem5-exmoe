from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from benchmarks.router_trace.artifacts import tensor_from_aggregate, write_batch, validate_batch
from benchmarks.router_trace.pilot import measure_overhead
from benchmarks.router_trace.models import mock_model, seed_all
from benchmarks.router_trace.decode import DecodeOptions
from test_pipeline import execute, prompts


class ReadinessTests(unittest.TestCase):
    def test_nested_backup_preserves_previous_receipt(self):
        from benchmarks.router_trace.server import backup_run
        from benchmarks.router_trace.common import read_json, sha256
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            source = root/"run"
            source.mkdir()
            data, manifest, patch_text = execute(batch=1)
            write_batch(source, data, manifest, patch_text)
            backup_run(source, root/"backup")
            original_receipt = sha256(root/"backup/backup_receipt.json")
            receipt = backup_run(root/"backup", root/"restored")
            self.assertEqual(sha256(root/"restored/backup_receipt.json"), original_receipt)
            for name, expected in read_json(root/"restored"/receipt["receipt"])["files"].items():
                self.assertEqual(sha256(root/"restored"/name), expected)

    def test_independent_repeat_plan(self):
        import argparse
        from benchmarks.router_trace.cli import run_matrix
        from benchmarks.router_trace.common import ROOT, read_json, write_json
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            c = read_json(ROOT/"configs/mock.json")
            c["repeats"] = 3
            write_json(root/"config.json", c)
            for repeat in range(3):
                args = argparse.Namespace(config=root/"config.json", prompts=ROOT/"configs/mock_prompts.json",
                                          out=root/f"r{repeat}", dry_run=True, resume=False,
                                          repeat_id=repeat, measure_overhead=False)
                run_matrix(args)
                plan = read_json(args.out/"plan.json")
                self.assertEqual({b["repeat_id"] for b in plan["batches"]}, {repeat})
                self.assertEqual(len(plan["batches"]), 5)
                self.assertEqual(plan["repeat_execution"], "separate_process")
            args.repeat_id = 3
            with self.assertRaises(ValueError):
                run_matrix(args)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_uint8_matches_uint32_with_boundaries_and_zeroes(self):
        data, m, patch = execute(batch=4)
        wide = tensor_from_aggregate(data["aggregate"], data["steps"], m)
        m["load_tensor_dtype"] = "uint8"
        compact = tensor_from_aggregate(data["aggregate"], data["steps"], m)
        self.assertEqual(compact["load"].dtype, np.uint8)
        for key in wide:
            self.assertTrue(np.array_equal(wide[key], compact[key]))
        with tempfile.TemporaryDirectory() as t:
            write_batch(Path(t), data, m, patch)
            self.assertTrue(validate_batch(Path(t))["passed"])

    def test_uint8_64_and_256_reduction_and_overflow(self):
        rows = [dict(decode_step=1, layer_id=7, expert_id=i, token_load=64 if i < 4 else 0,
                     active_batch_size=64) for i in range(60)]
        steps = [dict(decode_step=1, active_batch_size=64, terminal_probe=True)]
        m = dict(experiment_id="x", repeat_id=2, batch_id="b64", mode="fixed_active",
                 inventory=[dict(layer_id=7, moe_layer_index=0, num_experts=60)], load_tensor_dtype="uint8")
        result = tensor_from_aggregate(rows, steps, m)
        self.assertEqual(result["load"].sum(dtype=np.uint64), 256)
        self.assertEqual(int(result["load"].max()), 64)
        bad = deepcopy(rows)
        bad[0].update(token_load=256, active_batch_size=256)
        with self.assertRaises(ValueError):
            tensor_from_aggregate(bad, steps, m)

    def test_overhead_measurement_cpu_only(self):
        seed_all(18)
        report = measure_overhead(mock_model(layers=1), prompts(), DecodeOptions(2, True, prefill_chunk=7, eos_ids=(0,)), pairs=1)
        self.assertTrue(report["passed"])
        for side in ("on", "off"):
            r = report["records"][0][side]
            self.assertGreater(r["wall_ns"], 0)
            self.assertGreater(r["timings"]["prefill_and_first_sample_wall_ns"], 0)
            self.assertIsNone(r["peak_allocated_bytes"])

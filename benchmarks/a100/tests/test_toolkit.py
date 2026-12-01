from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import digest, expand_cases, load_config, summarize, write_json
from export_results import export, read_verified_run
from run import main, measure_cuda


class PlanningTests(unittest.TestCase):
    def test_profiles_and_logical_counts(self):
        smoke = expand_cases(load_config(ROOT/"configs/smoke.json"))
        full = expand_cases(load_config(ROOT/"configs/moe_decode_example.json"))
        self.assertEqual(len(smoke), 12)
        self.assertEqual(len(full), 39)
        self.assertEqual(len({c["id"] for c in full}), 39)
        self.assertEqual(smoke[0]["matmul_flops"], 2*1*64*192)
        self.assertEqual(smoke[0]["logical_io_bytes"], 2*(64 + 64*192 + 192))
        self.assertEqual(smoke, expand_cases(load_config(ROOT/"configs/smoke.json")))

    def test_reject_invalid_shapes_and_unknown_fields(self):
        original = load_config(ROOT/"configs/smoke.json")
        edits = [lambda c: c["suites"][0].update(m=[0]),
                 lambda c: c["suites"][0].update(m=[True]),
                 lambda c: c["suites"][0].update(m=[1, 1]),
                 lambda c: c["suites"][1].update(q_heads=3),
                 lambda c: c["suites"][2].update(top_k=5),
                 lambda c: c["suites"][0].update(unknown=1),
                 lambda c: c["suites"].append(copy.deepcopy(c["suites"][0]))]
        for edit in edits:
            config = copy.deepcopy(original)
            edit(config)
            with self.subTest(config=config), self.assertRaises(ValueError):
                expand_cases(config)

    def test_statistics(self):
        result = summarize([1., 2., 3., 4., 5.])
        self.assertEqual(result["median_us"], 3.)
        self.assertAlmostEqual(result["p95_us"], 4.8)
        for values in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                summarize(values)


class RunnerTests(unittest.TestCase):
    def test_plan_no_timing_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"new-run"
            argv = ["run.py", "--config", str(ROOT/"configs/smoke.json"), "--out", str(output)]
            with patch.object(sys, "argv", argv), patch("run.collect_environment", return_value={"unit_test": True}):
                self.assertEqual(main(), 0)
                before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
                self.assertEqual(main(), 2)
                after = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
                self.assertEqual(before, after)
            self.assertEqual(json.loads((output/"manifest.json").read_text())["status"], "planned")
            self.assertFalse((output/"cases.jsonl").exists())

    def test_event_units_and_batch_call_counts(self):
        # Fake events exercise bookkeeping only; they are NOT device measurements.
        class FakeEvent:
            def record(self):
                pass

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return .04  # milliseconds, i.e. 40 microseconds per batch

        class FakeCuda:
            @staticmethod
            def synchronize():
                pass

            @staticmethod
            def Event(enable_timing):
                return FakeEvent()

        class FakeTorch:
            cuda = FakeCuda()

        calls = []
        result = measure_cuda(lambda: calls.append(1), {"warmup": 2, "samples": 3, "inner_iterations": 4}, FakeTorch())
        self.assertEqual(len(calls), 2 + 3*4)
        self.assertEqual(result["cuda"]["median_us"], 10.)
        self.assertTrue(all(sample["cuda_batch_us"] == 40. for sample in result["samples"]))


def synthetic_export_fixture(root: Path) -> None:
    """Invented timings for parser unit tests ONLY; never retained as measured data."""
    config = load_config(ROOT/"configs/smoke.json")
    config["measurement"].update(samples=2, inner_iterations=2)
    case = expand_cases(config)[0]
    values = [2., 4.]
    timing = {"samples": [{"index": i, "calls": 2, "cuda_batch_us": v*2, "cuda_mean_us": v,
                           "wall_batch_us": v*2, "wall_mean_us": v} for i, v in enumerate(values)],
              "cuda": summarize(values), "wall": summarize(values)}
    write_json(root/"config.json", config)
    write_json(root/"plan.json", {"schema_version": 1, "cases": [case]})
    write_json(root/"manifest.json", {"schema_version": 1, "status": "completed", "mode": "cuda",
               "measurement_origin": "cuda_events_real_device", "config_sha256": digest(config),
               "case_count": 1, "gpu": {"name": "UNIT_TEST_SYNTHETIC_NOT_A_GPU"}})
    record = {"schema_version": 1, "mode": "cuda", "case": case, "implementation": "UNIT_TEST",
              "metadata": {}, "validation": {"passed": True}, "timing": timing}
    (root/"cases.jsonl").write_text(json.dumps(record) + "\n")


class ExportTests(unittest.TestCase):
    def test_export_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_export_fixture(root)
            export(root, root/"derived")
            result = json.loads((root/"derived/latency_table.json").read_text())
            self.assertEqual(result["entries"][0]["cuda"]["median_us"], 3.)
            with self.assertRaises(FileExistsError):
                export(root, root/"derived")

    def test_reject_cpu_failed_and_partial(self):
        for status, mode in (("correctness_passed", "cpu-check"), ("planned", "plan"), ("failed", "cuda")):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                synthetic_export_fixture(root)
                m = json.loads((root/"manifest.json").read_text())
                m.update(status=status, mode=mode)
                write_json(root/"manifest.json", m)
                with self.assertRaises(ValueError):
                    read_verified_run(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_export_fixture(root)
            (root/"cases.jsonl").write_text("")
            with self.assertRaises(ValueError):
                read_verified_run(root)

    def test_reject_corrupt_units_duplicate_and_summary(self):
        for corruption in ("units", "duplicate", "summary", "config"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                synthetic_export_fixture(root)
                path = root/"cases.jsonl"
                record = json.loads(path.read_text())
                if corruption == "units":
                    record["timing"]["samples"][0]["cuda_mean_us"] *= 1000
                elif corruption == "summary":
                    record["timing"]["cuda"]["median_us"] = 100
                elif corruption == "config":
                    (root/"config.json").write_text("{}")
                path.write_text((json.dumps(record)+"\n")*(2 if corruption == "duplicate" else 1))
                with self.assertRaises(ValueError):
                    read_verified_run(root)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed; CPU numerical tests unavailable")
class NumericalTests(unittest.TestCase):
    def test_all_operators_fp16_and_bf16(self):
        import torch
        from operators import build_operator, validate_operator
        torch.set_num_threads(1)
        config = load_config(ROOT/"configs/smoke.json")
        with torch.inference_mode():
            for dtype in ("float16", "bfloat16"):
                config["dtype"] = dtype
                for case in expand_cases(config):
                    with self.subTest(dtype=dtype, case=case["id"]):
                        op = build_operator(case, torch.device("cpu"), "math")
                        self.assertTrue(validate_operator(op, dtype)["passed"])

    def test_routing_conservation(self):
        from operators import route_slots
        for mode in ("balanced", "skewed"):
            ids = route_slots(17, 8, 2, mode)
            self.assertEqual(len(ids), 34)
            self.assertTrue(all(len(set(ids[i:i+2])) == 2 for i in range(0, 34, 2)))
            counts = [ids.count(e) for e in range(8)]
            self.assertEqual(sum(counts), 34)
            if mode == "balanced":
                self.assertLessEqual(max(counts)-min(counts), 1)
            else:
                self.assertEqual(counts, [17, 17, 0, 0, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from benchmarks.router_trace.pilot import verify_equivalence
from benchmarks.router_trace.models import mock_model, seed_all
from benchmarks.router_trace.decode import DecodeOptions, run_decode
from benchmarks.router_trace.collector import Collector
from benchmarks.router_trace.artifacts import write_batch, replay_expert
from test_pipeline import prompts, execute


class PilotTask04Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        seed_all(29)

    def test_actual_reference_compares_routes_weights_and_dispatch(self):
        import json
        with tempfile.TemporaryDirectory() as t:
            report = verify_equivalence(mock_model(layers=1), prompts(), DecodeOptions(3, True, prefill_chunk=7, eos_ids=(0,)), output_dir=Path(t))
            original = json.loads((Path(t)/'equivalence-original.json').read_text())
            observed = json.loads((Path(t)/'equivalence-traced.json').read_text())
            self.assertEqual(original, observed)
        self.assertEqual(report['original_route_sha256'], report['traced_route_sha256'])
        self.assertEqual(report['original_witness_sha256'], report['traced_witness_sha256'])
        self.assertEqual(report['logits_max_abs_error'], 0)
        self.assertEqual(report['compared_dispatch_outputs'], 3)
        self.assertEqual(report['compared_expert_input_tensors'], 24)

    def test_reference_rejects_corrupt_observed_weight(self):
        original = Collector.capture
        def corrupt(self, *args, **kwargs):
            original(self, *args, **kwargs)
            # Instrumented Adapter calls capture from this filename; original
            # reference calls it from reference.py. Change observation only.
            import inspect
            if inspect.currentframe().f_back.f_code.co_filename.startswith('<router_trace:') and self.context:
                self.records[-1]['weights'].zero_()
        with patch.object(Collector, 'capture', corrupt):
            with self.assertRaisesRegex(ValueError, 'changed raw'):
                verify_equivalence(mock_model(layers=1), prompts(), DecodeOptions(2, True, prefill_chunk=7, eos_ids=(0,)))

    def test_probe_timing_forward_types_and_replay_filter(self):
        d = run_decode(mock_model(layers=1), prompts(), Collector(False), DecodeOptions(128, True, prefill_chunk=7, eos_ids=(0,)))
        kinds = [x['forward_type'] for x in d['forward_types']]
        self.assertEqual(kinds.count('normal_decode'), 127)
        self.assertEqual(kinds.count('terminal_probe'), 1)
        self.assertEqual(d['requests'][0]['generated_token_count'], 128)
        self.assertGreater(d['timings']['terminal_probe_wall_ns'], 0)
        self.assertGreater(d['timings']['normal_decode_and_sampling_wall_ns'], 0)
        data, manifest, delta = execute(batch=1)
        with tempfile.TemporaryDirectory() as t:
            write_batch(Path(t), data, manifest, delta)
            all_steps = replay_expert(Path(t), 0, 0)
            normal = replay_expert(Path(t), 0, 0, include_terminal_probe=False)
            self.assertEqual(len(normal)+1, len(all_steps))
            self.assertFalse(any(x['terminal_probe'] for x in normal))

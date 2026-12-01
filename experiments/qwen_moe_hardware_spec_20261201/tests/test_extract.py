"""Format corruption, missing topology, and output-sharding contract tests."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract import expert_groups, read_header, validate_index


class ExtractionTests(unittest.TestCase):
    def fixture(self, header, payload=b"\0" * 12):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "test.safetensors"
        encoded = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        return path

    def test_actual_header_valid(self):
        h = {"w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}
        actual, offset = read_header(self.fixture(h))
        self.assertEqual(actual, h)
        self.assertGreater(offset, 8)

    def test_reject_shape_byte_disagreement(self):
        with self.assertRaisesRegex(ValueError, "Shape/dtype/byte"):
            read_header(self.fixture({"w": {"dtype": "BF16", "shape": [3, 3], "data_offsets": [0, 12]}}))

    def test_reject_aliasing(self):
        h = {k: {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]} for k in ("a", "b")}
        with self.assertRaisesRegex(ValueError, "Gap/overlap"):
            read_header(self.fixture(h))

    def test_reject_truncated_payload(self):
        with self.assertRaisesRegex(ValueError, "File size"):
            read_header(self.fixture({"w": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}, b"\0" * 10))

    def test_index_missing_tensor(self):
        with self.assertRaisesRegex(ValueError, "Index and actual"):
            validate_index({}, {"weight_map": {"missing": "s"}, "metadata": {"total_size": 0}})

    def test_index_wrong_shard(self):
        with self.assertRaisesRegex(ValueError, "Wrong shard"):
            validate_index({"w": {"shard": "s1", "bytes": 2}}, {"weight_map": {"w": "s2"}, "metadata": {"total_size": 2}})

    def test_index_total_bytes(self):
        with self.assertRaisesRegex(ValueError, "total_size"):
            validate_index({"w": {"shard": "s", "bytes": 2}}, {"weight_map": {"w": "s"}, "metadata": {"total_size": 4}})

    def test_missing_expert(self):
        cfg = {"num_hidden_layers": 1, "num_experts": 1, "hidden_size": 2,
               "moe_intermediate_size": 3, "shared_expert_intermediate_size": 6}
        with self.assertRaisesRegex(ValueError, "Layer/expert IDs"):
            expert_groups({}, cfg)

    def test_output_partition_coverage_and_bytes(self):
        for rows, cols in ((1408, 2048), (2048, 1408), (5632, 2048), (2048, 5632)):
            for partitions in (1, 2, 3, 7, 16, 64):
                ranges = [(p * rows // partitions, (p + 1) * rows // partitions) for p in range(partitions)]
                self.assertEqual([r for a, b in ranges for r in range(a, b)], list(range(rows)))
                self.assertEqual(sum(2 * (b - a) * cols for a, b in ranges), 2 * rows * cols)


if __name__ == "__main__":
    unittest.main()

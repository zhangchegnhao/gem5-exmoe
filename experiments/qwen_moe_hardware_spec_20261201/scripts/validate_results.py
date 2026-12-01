"""Independent acceptance checks against the generated full tensor inventory."""
import json
from pathlib import Path
import sys
from collections import Counter
from extract import sha_file


def main() -> None:
    root = Path(sys.argv[1])
    def read(name):
        return json.loads((root / name).read_text())
    shapes = read("expert_matrix_shapes.json")
    inventory = shapes["all_tensors"]
    groups = shapes["experts"]
    architecture = read("expert_architecture.json")
    storage = read("expert_storage_report.json")
    probe = read("runtime_probe.json")
    provenance = read("provenance.json")
    assert len(provenance["shards"]) == 8
    range_mode = provenance["range_evidence"]
    assert all(s["official_sha256_match"] is None if range_mode else s["official_sha256_match"] for s in provenance["shards"])
    assert len(groups) == 1464 and shapes["expert_matrix_count"] == 4392
    assert architecture["transformer_layers"] == 24
    if not range_mode:
        assert architecture["layer_weights_independent"]["distinct_expert_matrix_contents"]
    else:
        assert architecture["layer_weights_independent"]["distinct_expert_matrix_contents"] is None
        assert sum(t["payload_downloaded"] for t in inventory.values()) == 14
    assert Counter(e["kind"] for e in groups) == {"routed": 1440, "shared": 24}
    for layer in range(24):
        subset = [e for e in groups if e["layer"] == layer]
        assert sorted(e["expert"] for e in subset if e["kind"] == "routed") == list(range(60))
        assert len([e for e in subset if e["kind"] == "shared"]) == 1
    for e in groups:
        for key in e["tensors"].values():
            t = inventory[key]
            assert t["storage_dtype"] == "BF16" and t["tensor_dtype"] == "torch.bfloat16"
            assert t["contiguous"] and t["stride"] == [t["shape"][1], 1]
            assert t["bytes"] == 2 * t["parameters"]
    assert sum(t["bytes"] for t in inventory.values()) == storage["all_model"]["bytes"] == 28_631_568_384
    assert storage["one_routed_expert"]["bytes"] == 17_301_504
    assert storage["one_shared_expert"]["bytes"] == 69_206_016
    assert storage["all_experts"]["bytes"] == sum(e["bytes"] for e in groups)
    assert sum(v["bytes"] for v in storage["categories"].values()) == storage["all_model"]["bytes"]
    assert all(x["formula_bitwise_match"] and x["all_outputs_finite"] for x in probe["expert_cases"])
    assert len(probe["expert_cases"]) == 16
    if range_mode:
        assert probe["complete_moe_case"] is None
        assert probe["router_shared_case"]["selected_probability_sum_before_cast"] < 1
        assert probe["router_shared_case"]["all_outputs_finite"]
    else:
        assert probe["complete_moe_case"]["formula_bitwise_match"]
        assert probe["complete_moe_case"]["selected_probability_sum_before_cast"] < 1
    for name, expected in read("artifact_hashes.json").items():
        assert sha_file(root / name) == expected, name
    print(json.dumps({"status": "PASS", "shards": 8, "layers": 24, "experts": 1464,
                      "expert_matrices": 4392, "all_tensors": len(inventory), "ffn_runtime_cases": 16,
                      "complete_moe_runtime_cases": 0 if range_mode else 1,
                      "evidence_mode": "all actual headers + 14 real tensor payloads" if range_mode else "complete checkpoint",
                      "full_shard_SHA256_verified": not range_mode, "artifact_hashes": "PASS"}, indent=2))


if __name__ == "__main__":
    main()

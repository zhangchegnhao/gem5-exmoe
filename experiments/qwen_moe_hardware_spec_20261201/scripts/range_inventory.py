"""Audit serialized tensor descriptors from actual remote safetensors headers."""
import hashlib
import json
import math


def inspect_ranges(root, out, official):
    from extract import WIDTHS, dump, sha_file
    manifest = json.loads((root / "sources/range_manifest.json").read_text())
    inventory = {}
    shards = []
    payloads = {p["tensor"]: p for p in manifest["payloads"]}
    for record in manifest["headers"]:
        name = record["shard"]
        path = root / "sources/ranges" / record["local_file"]
        assert sha_file(path) == record["sha256"]
        prefix = root / "sources/ranges" / record["prefix"]["local_file"]
        assert sha_file(prefix) == record["prefix"]["sha256"]
        import struct
        assert struct.unpack("<Q", prefix.read_bytes())[0] == path.stat().st_size
        assert record["content_range_verified"] and record["prefix"]["content_range_verified"]
        assert record["remote_file_bytes"] == official[name]["size"]
        header = json.loads(path.read_bytes())
        dump(out / (name + ".header.json"), header)
        base = 8 + path.stat().st_size
        cursor = 0
        for key, h in sorted(((k, v) for k, v in header.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"]):
            start, end = h["data_offsets"]
            assert start == cursor and end >= start
            assert all(type(n) is int and n >= 0 for n in h["shape"])
            count = math.prod(h["shape"])
            assert end - start == count * WIDTHS[h["dtype"]]
            cursor = end
            assert key not in inventory
            sample = payloads.get(key)
            if sample:
                assert sample["range"] == [base + start, base + end - 1]
                assert sample["dtype"] == h["dtype"] and sample["shape"] == h["shape"]
                assert sha_file(root / "sources/ranges" / sample["local_file"]) == sample["sha256"]
            assert h["dtype"] == "BF16", "Report currently audits this BF16 checkpoint"
            inventory[key] = {"shape": h["shape"], "storage_dtype": h["dtype"], "tensor_dtype": "torch.bfloat16",
                              "dtype_evidence": "BF16 serialized tensor descriptor in real safetensors file header",
                              "parameters": count, "bytes": end - start, "shard": name,
                              "payload_relative_offsets": h["data_offsets"], "file_absolute_offsets": [base + start, base + end],
                              "contiguous": True, "stride": [math.prod(h["shape"][i+1:]) for i in range(len(h["shape"]))],
                              "layout_evidence": "safetensors contiguous C-order format; no stride field",
                              "tensor_sha256": sample["sha256"] if sample else None,
                              "payload_downloaded": bool(sample)}
        assert base + cursor == official[name]["size"]
        shards.append({"file": name, "sha256": official[name]["lfs"]["sha256"],
                       "official_sha256_match": None, "sha256_status": "official expected digest only; full payload not fetched",
                       "file_bytes": official[name]["size"], "header_and_prefix_bytes": base,
                       "header_sha256": record["sha256"]})
        print(f"All tensor descriptors audited: {name}", flush=True)
    return inventory, shards

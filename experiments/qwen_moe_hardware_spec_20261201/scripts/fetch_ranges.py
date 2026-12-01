"""Read every real shard header and selected complete tensor payloads via HTTP Range.

No fabricated tensors, sparse placeholders or zero-filled checkpoint files.
SHA256 covers the bytes actually fetched; full LFS hashes are recorded but are
not claimed verified by this partial-content audit.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from fetch import ROOT, REV, BASE


def request_range(name: str, start: int, end: int, dest: Path, total: int) -> dict:
    response = dest.with_suffix(dest.suffix + ".response")
    if not dest.exists():
        partial = dest.with_suffix(dest.suffix + ".part")
        url = f"{BASE}/{name}?audit_range={start}-{end}"
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--max-time", "600",
                        "-r", f"{start}-{end}", "-D", str(response), url, "-o", str(partial)], check=True)
        partial.rename(dest)
    matches = re.findall(r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)", response.read_text(), re.I)
    assert matches and tuple(map(int, matches[-1])) == (start, end, total), dest
    assert dest.stat().st_size == end - start + 1
    # Signed redirect URLs can expire; retain only stable evidence, not URL query credentials.
    response.write_text(f"HTTP status: 206\nContent-Range: bytes {start}-{end}/{total}\n")
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {"shard": name, "range": [start, end], "remote_file_bytes": total,
            "local_file": dest.name, "sha256": digest, "http_status": 206,
            "url": f"{BASE}/{name}", "content_range_verified": True}


def main() -> None:
    root = ROOT / "sources/ranges"
    root.mkdir(exist_ok=True)
    api = json.loads((ROOT / "sources/model_api.json").read_text())
    index = json.loads((ROOT / "sources/model.safetensors.index.json").read_text())
    official = {s["rfilename"]: s for s in api["siblings"]}
    manifest = {"model_revision": REV, "full_shard_sha256_verified": False, "headers": [], "payloads": []}
    inventory = {}
    for name in sorted(set(index["weight_map"].values())):
        size = official[name]["size"]
        prefix = root / (name + ".prefix")
        prefix_record = request_range(name, 0, 7, prefix, size)
        n = struct.unpack("<Q", prefix.read_bytes())[0]
        assert n < 100_000_000
        header = root / (name + ".header")
        record = request_range(name, 8, 7 + n, header, size)
        record["prefix"] = prefix_record
        record["official_full_file_sha256_unverified"] = official[name]["lfs"]["sha256"]
        manifest["headers"].append(record)
        for key, value in json.loads(header.read_bytes()).items():
            if key != "__metadata__":
                assert key not in inventory
                inventory[key] = {**value, "shard": name, "payload_start": 8 + n}
        print(f"Header verified: {name}", flush=True)
    assert set(inventory) == set(index["weight_map"])
    # Two routed experts and the shared expert at layer zero support two dtypes
    # and two GEMV/Skinny-GEMM shapes; all layers are independently header-audited.
    keys = []
    for prefix in ("model.layers.0.mlp.experts.0.", "model.layers.12.mlp.experts.17.",
                   "model.layers.23.mlp.experts.59.", "model.layers.0.mlp.shared_expert."):
        keys.extend(prefix + p + ".weight" for p in ("gate_proj", "up_proj", "down_proj"))
    keys += ["model.layers.0.mlp.gate.weight", "model.layers.0.mlp.shared_expert_gate.weight"]

    def payload(key: str) -> dict:
        row = inventory[key]
        start, stop = [v + row["payload_start"] for v in row["data_offsets"]]
        dest = root / (key + ".bin")
        record = request_range(row["shard"], start, stop - 1, dest, official[row["shard"]]["size"])
        record.update({"tensor": key, "shape": row["shape"], "dtype": row["dtype"]})
        print(f"Payload verified: {key}", flush=True)
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest["payloads"] = list(pool.map(payload, keys))
    (ROOT / "sources/range_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

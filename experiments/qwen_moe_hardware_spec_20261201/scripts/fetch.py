"""Fetch the pinned official checkpoint, validating complete shard SHA256 hashes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
REV = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"
BASE = f"https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/resolve/{REV}"


def fetch(url: str, path: Path) -> None:
    if path.exists():
        return
    temporary = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "3",
                    "--connect-timeout", "30", "-C", "-", "-sS", url,
                    "-o", str(temporary)], check=True)
    temporary.rename(path)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    fetch(f"https://huggingface.co/api/models/Qwen/Qwen1.5-MoE-A2.7B/revision/{REV}?blobs=true",
          ROOT / "sources/model_api.json")
    api = json.loads((ROOT / "sources/model_api.json").read_text())
    assert api["sha"] == REV
    for name in ("config.json", "model.safetensors.index.json", "LICENSE", "README.md"):
        fetch(f"{BASE}/{name}", ROOT / "sources" / name)
    for name in ("modeling_qwen2_moe.py", "configuration_qwen2_moe.py"):
        fetch(f"https://raw.githubusercontent.com/huggingface/transformers/v4.46.3/src/transformers/models/qwen2_moe/{name}",
              ROOT / "sources" / name)
    shards = [s for s in api["siblings"] if s["rfilename"].endswith(".safetensors")]

    def shard(s: dict) -> dict:
        path = ROOT / "weights" / s["rfilename"]
        start = time.time()
        fetch(f"{BASE}/{s['rfilename']}?download=true", path)
        sha = digest(path)
        assert sha == s["lfs"]["sha256"], f"Hash mismatch: {path}"
        assert path.stat().st_size == s["size"]
        record = {"file": path.name, "bytes": path.stat().st_size, "sha256": sha,
                  "official_lfs_sha256_match": True, "elapsed_seconds": time.time() - start}
        print(json.dumps(record), flush=True)
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(shard, shards))
    (ROOT / "sources/download_manifest.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

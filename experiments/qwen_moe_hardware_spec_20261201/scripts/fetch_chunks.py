"""Optional accelerated transport; official manifest SHA256 remains authoritative.

Range responses are checked before assembling complete standard safetensors files.
Interrupted runs reuse checked chunks; no user files are removed.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re
import subprocess
import time
from fetch import ROOT, REV, digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="https://hf-mirror.com")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    api = json.loads((ROOT / "sources/model_api.json").read_text())
    files = [s for s in api["siblings"] if s["rfilename"].endswith(".safetensors")]
    chunk_size = 32 << 20
    jobs = []
    for f in files:
        if (ROOT / "weights" / f["rfilename"]).exists():
            continue
        for start in range(0, f["size"], chunk_size):
            jobs.append((f, start, min(start + chunk_size, f["size"]) - 1))
    folder = ROOT / "weights/chunks"
    folder.mkdir(exist_ok=True)

    def chunk(job: tuple) -> None:
        f, start, end = job
        p = folder / f"{f['rfilename']}.{start}"
        if p.exists() and p.stat().st_size == end - start + 1:
            return
        partial = p.with_suffix(p.suffix + ".part")
        headers = p.with_suffix(p.suffix + ".headers")
        url = f"{args.host}/Qwen/Qwen1.5-MoE-A2.7B/resolve/{REV}/{f['rfilename']}?range_start={start}"
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--connect-timeout", "30", "--max-time", "300",
                        "-r", f"{start}-{end}", "-D", str(headers), url, "-o", str(partial)], check=True)
        ranges = re.findall(r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)", headers.read_text(), re.I)
        if not ranges or tuple(map(int, ranges[-1])) != (start, end, f["size"]):
            raise ValueError(f"Invalid Content-Range: {p.name}")
        assert partial.stat().st_size == end - start + 1
        partial.rename(p)

    t = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(chunk, jobs), 1):
            if count % 16 == 0:
                print(f"Chunks {count}/{len(jobs)}; elapsed {time.time()-t:.1f}s", flush=True)
    manifest = []
    for f in files:
        target = ROOT / "weights" / f["rfilename"]
        if not target.exists():
            partial = target.with_suffix(".assembling")
            with partial.open("wb") as dest:
                for start in range(0, f["size"], chunk_size):
                    with (folder / f"{f['rfilename']}.{start}").open("rb") as source:
                        for block in iter(lambda: source.read(8 << 20), b""):
                            dest.write(block)
            assert digest(partial) == f["lfs"]["sha256"], target.name
            partial.rename(target)
        sha = digest(target)
        assert sha == f["lfs"]["sha256"]
        manifest.append({"file": target.name, "bytes": target.stat().st_size, "sha256": sha,
                         "official_lfs_sha256_match": True, "transport": args.host})
        print(f"Verified full shard: {target.name}", flush=True)
    (ROOT / "sources/download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

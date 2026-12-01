"""Read-only environment checks, offline snapshot verification and safe local backup."""
from __future__ import annotations

import shutil
import importlib.metadata
from pathlib import Path

from .common import MODEL_ID, REVISION, ROOT, collect_environment, read_json, require, sha256, write_json


def check_environment(require_cuda: bool = False) -> dict:
    import torch
    import transformers
    report = collect_environment()
    report.update(torch=torch.__version__, transformers=transformers.__version__,
                  cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available())
    errors = []
    for line in (ROOT/"requirements.lock").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            name, expected = line.split("==")
            try:
                actual = importlib.metadata.version(name)
                if actual != expected:
                    errors.append(f"dependency lock mismatch: {name} {actual} != {expected}")
            except importlib.metadata.PackageNotFoundError:
                errors.append(f"missing locked dependency: {name}")
    if torch.__version__.split("+")[0] != "2.5.1" or transformers.__version__ != "4.46.3":
        errors.append("requires torch2.5.1 / transformers4.46.3")
    if require_cuda:
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable")
        else:
            p = torch.cuda.get_device_properties(0)
            report["gpu"] = dict(name=p.name, total_memory_bytes=p.total_memory,
                                 capability=list(torch.cuda.get_device_capability(0)),
                                 bf16=torch.cuda.is_bf16_supported(), devices=torch.cuda.device_count())
            if "A100" not in p.name or "MIG" in p.name or p.total_memory < 70*1024**3:
                errors.append("requires a full A100 80GB, not a MIG slice")
            if not torch.cuda.is_bf16_supported() or torch.version.cuda != "12.1":
                errors.append("requires BF16 and pinned cu121 wheel")
            if torch.cuda.device_count() != 1:
                errors.append("expose exactly one GPU using CUDA_VISIBLE_DEVICES")
            try:
                from torch.nn.attention import sdpa_kernel, SDPBackend
                q = torch.randn((1, 2, 8, 8), device="cuda", dtype=torch.bfloat16)
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
                torch.cuda.synchronize()
            except Exception as exc:
                errors.append(f"CUDA/SDPA smoke failed: {exc}")
    report.update(passed=not errors, errors=errors)
    return report


def inspect_snapshot(path: Path, include_weights: bool = True) -> dict:
    """No network calls. Hash the provided fixed snapshot for reproducibility."""
    require(sha256(path/"config.json") == sha256(ROOT/"provenance/qwen_config.json"), "unreviewed Qwen config")
    require(sha256(path/"generation_config.json") == sha256(ROOT/"provenance/generation_config.json"), "unreviewed EOS config")
    require(sha256(path/"tokenizer_config.json") == "d30087dd5f3fe386f6d6c029a449798f118ff0afde8824c4d618eb9523d931e6", "tokenizer config mismatch")
    if path.name != REVISION:
        provenance = read_json(path/"snapshot_provenance.json")
        require(provenance["model_id"] == MODEL_ID and provenance["revision"] == REVISION,
                "copied snapshot requires declared pinned revision")
    tokenizer_files = [p for p in path.iterdir() if p.is_file() and
                       (p.name.startswith("tokenizer") or p.name in ("vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"))]
    result = dict(model_id=MODEL_ID, revision=REVISION, snapshot=str(path.resolve()),
                  config_sha256=sha256(path/"config.json"),
                  tokenizer_files_sha256={p.name: sha256(p) for p in tokenizer_files})
    if include_weights:
        index = path/"model.safetensors.index.json"
        require(sha256(index) == "ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53", "weight index differs")
        weight_map = read_json(index)["weight_map"]
        names = sorted(set(weight_map.values()))
        require(len(names) == 8 and all(Path(n).name == n for n in names), "invalid shard names")
        from safetensors import safe_open
        elements = 0
        for name in names:
            with safe_open(path/name, framework="pt", device="cpu") as f:
                expected = {k for k, v in weight_map.items() if v == name}
                require(set(f.keys()) == expected, "shard keys differ from index")
                for key in f.keys():
                    view = f.get_slice(key)
                    require(view.get_dtype() == "BF16", "non-BF16 checkpoint tensor")
                    import math
                    elements += math.prod(view.get_shape())
        require(elements == 14315784192, "checkpoint parameter count mismatch")
        result["weight_files_sha256"] = {n: sha256(path/n) for n in names}
        result["index_sha256"] = sha256(index)
    return result


def backup_run(source: Path, destination: Path):
    """Copy to a new local/mounted destination and revalidate every committed batch."""
    from .artifacts import validate_batch
    source, destination = source.resolve(), destination.resolve()
    require(source.is_dir() and not destination.exists() and not destination.is_relative_to(source),
            "backup target must be new and outside source")
    commits = sorted(source.rglob("COMMITTED.json"))
    require(bool(commits), "no committed batches to back up")
    for c in commits:
        validate_batch(c.parent)
    require(not any(p.is_symlink() for p in source.rglob("*")), "backup refuses symlinks")
    before = {str(p.relative_to(source)): sha256(p) for p in source.rglob("*") if p.is_file()}
    shutil.copytree(source, destination)
    for name, digest in before.items():
        require(sha256(destination/name) == digest and sha256(source/name) == digest,
                "backup checksum mismatch or source changed during copy; retry with quiescent source")
    for c in commits:
        validate_batch(destination/c.parent.relative_to(source))
    receipt = destination/"backup_receipt.json"
    number = 1
    while receipt.exists():
        receipt = destination/f"backup_receipt-{number:03d}.json"
        number += 1
    write_json(receipt, dict(source=str(source), files=before,
                                                      committed_batches=len(commits), verified=True))
    return dict(verified=True, committed_batches=len(commits), files=len(before), receipt=receipt.name)

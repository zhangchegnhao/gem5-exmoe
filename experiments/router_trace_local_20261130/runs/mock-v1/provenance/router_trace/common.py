"""Shared provenance helpers; reuse the existing A100 toolkit without changing it."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = "router-trace/1.0"
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B"
REVISION = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"


def sibling_module(name: str):
    path = ROOT.parent / "a100" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"a100_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_common = sibling_module("common")
canonical = _common.canonical
digest = _common.digest
write_json = _common.write_json
collect_environment = sibling_module("collect_env").collect_environment


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def source_files() -> list[Path]:
    own = [p for p in ROOT.rglob("*") if p.is_file() and
           p.suffix in {".py", ".json", ".md", ".lock", ".sh"} and
           "__pycache__" not in p.parts]
    return sorted(own + [ROOT.parent / "a100" / f for f in ("common.py", "collect_env.py")])

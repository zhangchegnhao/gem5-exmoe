"""Verify frozen inputs/source bundle without loading weights or accessing CUDA."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
checks = json.loads((root/"SHA256SUMS.json").read_text())
for name, expected in checks["files"].items():
    path = root/name
    assert path.resolve().is_relative_to(root.resolve()), name
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    assert h.hexdigest() == expected, f"Checksum mismatch: {name}"
print(json.dumps(dict(passed=True, verified_files=len(checks["files"]))))

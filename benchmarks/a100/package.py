#!/usr/bin/env python3
"""Create a portable source-only toolkit archive; no weights, runs or dependencies."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    files = sorted({p for pattern in ("*.py", "*.md", "requirements.txt", "configs/*.json", "tests/*.py")
                    for p in root.glob(pattern)})
    contents = {str(p.relative_to(root)): p.read_bytes() for p in files}
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    contents["SOURCE_SHA256.json"] = (json.dumps(checksums, indent=2) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: never replace an existing deliverable.
    with args.out.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in contents.items():
            info = tarfile.TarInfo(f"a100/{name}")
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            archive.addfile(info, io.BytesIO(data))
    print(f"{len(files)} files -> {args.out}")


if __name__ == "__main__":
    main()

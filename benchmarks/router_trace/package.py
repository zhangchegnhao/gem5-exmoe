"""Create a new source-only archive including the reused A100 helper modules."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tarfile

from .common import ROOT, source_files, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = source_files()
    checksums = {"benchmarks/"+str(p.relative_to(ROOT.parent)): sha256(p) for p in files}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for p in files:
            tar.add(p, arcname="benchmarks/"+str(p.relative_to(ROOT.parent)), recursive=False)
        data = (json.dumps(checksums, indent=2)+"\n").encode()
        info = tarfile.TarInfo("SOURCE_SHA256.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    print(f"Packaged {len(files)} source/config/lock files; no model or run data")


if __name__ == "__main__":
    main()

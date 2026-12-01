"""Read-only Pilot export integrity, Parquet/NPZ reload and replay verification."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import pyarrow.parquet as pq
from benchmarks.router_trace.artifacts import validate_batch, replay_expert

p = argparse.ArgumentParser()
p.add_argument('root', type=Path)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
assert not a.out.exists()
checksums = a.root / 'export-sha256.json'
hashes = json.loads(checksums.read_text())['files']
for rel, expected in hashes.items():
    path = a.root / rel
    assert path.resolve().is_relative_to(a.root.resolve()) and path.is_file(), rel
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8388608), b''):
            h.update(block)
    assert h.hexdigest() == expected, rel
records = []
for commit in sorted((a.root / 'results').rglob('COMMITTED.json')):
    attempt = commit.parent
    result = validate_batch(attempt, require_checkpoint=True)
    replay = replay_expert(attempt, 0, 0, include_terminal_probe=False)
    assert all(not row['terminal_probe'] for row in replay)
    records.append(dict(path=str(attempt.relative_to(a.root)), validation=result,
                        replay_points=len(replay), replay_sha256=hashlib.sha256(json.dumps(replay,sort_keys=True).encode()).hexdigest()))
parquet_count = npz_count = 0
for file in (a.root / 'results').rglob('*.parquet'):
    pq.ParquetFile(file).read()
    parquet_count += 1
for file in (a.root / 'results').rglob('*.npz'):
    with np.load(file, allow_pickle=False) as arrays:
        for key in arrays.files:
            arrays[key].copy()
    npz_count += 1
assert records
report = dict(passed=True, source=str(a.root.resolve()), hashed_files=len(hashes),
              parquet_files_reloaded=parquet_count, npz_files_reloaded=npz_count,
              committed_batches=len(records), batches=records,
              incomplete_attempts=[str(x.parent.relative_to(a.root)) for x in (a.root/'results').rglob('manifest.json') if not (x.parent/'COMMITTED.json').exists()])
a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='batches'}))

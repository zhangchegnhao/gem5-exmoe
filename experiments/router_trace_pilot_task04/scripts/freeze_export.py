"""Freeze a stopped Pilot into a new export; preserve original server data."""
import argparse, hashlib, json, tarfile, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from benchmarks.router_trace.artifacts import validate_batch

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
p.add_argument('--archive',type=Path,required=True)
a=p.parse_args()
assert not a.archive.exists()
assert not (a.root/'export-sha256.json').exists()
reports=[]
for file in sorted((a.root/'results').rglob('COMMITTED.json')):
    reports.append(dict(path=str(file.parent.relative_to(a.root)),report=validate_batch(file.parent,require_checkpoint=True)))
assert reports
(a.root/'cloud-final-validation.json').write_text(json.dumps(dict(passed=True,batches=reports),indent=2)+'\n')
excluded={'models','range-repair-001','wheels','wheel-cache','offline-wheels'}
files={}
for file in sorted(a.root.rglob('*')):
    relative=file.relative_to(a.root)
    if relative.parts[0] in excluded or '__pycache__' in relative.parts or not file.is_file():
        continue
    assert not file.is_symlink()
    h=hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):
            h.update(block)
    files[str(relative)]=h.hexdigest()
manifest=a.root/'export-sha256.json'
manifest.write_text(json.dumps(dict(files=files,excluded_top_level=sorted(excluded),
    note='Weights, failed download binaries and wheel caches remain on server. Their provenance, hashes, failure evidence and logs are included.'),indent=2)+'\n')
start=time.perf_counter()
with tarfile.open(a.archive,'w:gz',compresslevel=3) as archive:
    for relative in list(files)+['export-sha256.json']:
        archive.add(a.root/relative,arcname=relative,recursive=False)
h=hashlib.sha256(a.archive.read_bytes()).hexdigest()
receipt=dict(archive=str(a.archive),sha256=h,bytes=a.archive.stat().st_size,files=len(files)+1,
             archive_wall_seconds=time.perf_counter()-start,source_preserved=True)
a.archive.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))

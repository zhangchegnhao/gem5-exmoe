"""Export committed traces only. Final export requires complete 380-batch CLI gate.
Read-only to trace source; writes a new tar plus per-file checksums. No deletion.
"""
import argparse,hashlib,json,tarfile,time,io
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('/data/router-task05'))
p.add_argument('--archive',type=Path,required=True);p.add_argument('--partial',action='store_true')
a=p.parse_args();assert not a.archive.exists();run=a.base/'results/repeat-000';plan=json.loads((run/'plan.json').read_text())
assert len(plan['batches'])==380 and {b['repeat_id'] for b in plan['batches']}=={0}
commits=sorted(run.glob('repeat-000/fixed_active/bs-*/*/attempt-*/COMMITTED.json'))
if not a.partial:
 done=json.loads((run/'COMPLETED.json').read_text());assert done['batch_count']==380 and len(commits)==380
 assert list((a.base/'logs').glob('accepted-cli-*.json'))
 assert not (run/'failure.json').exists()
files={};payload={}
def add(f):
 rel=str(f.relative_to(a.base));data=f.read_bytes();payload[rel]=data;files[rel]=hashlib.sha256(data).hexdigest()
for commit in commits:
 for rel,want in json.loads(commit.read_text())['files'].items():
  f=commit.parent/rel;assert hashlib.sha256(f.read_bytes()).hexdigest()==want
 for f in commit.parent.rglob('*'):
  if f.is_file():add(f)
for f in run.rglob('*'):
 if not f.is_file() or any(x.startswith('attempt-') for x in f.relative_to(run).parts):continue
 # Logs can still grow during partial backup; snapshot once, hash those exact bytes.
 add(f)
for directory in ['logs','checks']:
 for f in (a.base/directory).rglob('*'):
  if f.is_file():add(f)
for f in a.base.glob('*.json'):add(f)
manifest=dict(partial=a.partial,committed_batches=len(commits),planned_batches=380,files=files,source=str(a.base),source_preserved=True)
payload['export-sha256.json']=(json.dumps(manifest,indent=2)+'\n').encode()
start=time.perf_counter()
with tarfile.open(a.archive,'w:gz',compresslevel=3) as tar:
 for rel,data in payload.items():
  info=tarfile.TarInfo(rel);info.size=len(data);tar.addfile(info,io.BytesIO(data))
h=hashlib.sha256(a.archive.read_bytes()).hexdigest();receipt=dict(archive=str(a.archive),sha256=h,bytes=a.archive.stat().st_size,files=len(payload),committed_batches=len(commits),partial=a.partial,archive_seconds=time.perf_counter()-start)
a.archive.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))

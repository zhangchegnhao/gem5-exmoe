"""Restore a transferred Task05 archive safely; keep cloud and original archive."""
import argparse,hashlib,json,tarfile,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--destination',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
assert not a.destination.exists() and not a.report.exists()
receipt=json.loads(a.archive.with_suffix('.receipt.json').read_text());h=hashlib.sha256(a.archive.read_bytes()).hexdigest();assert h==receipt['sha256'] and a.archive.stat().st_size==receipt['bytes']
a.destination.mkdir(parents=True)
with tarfile.open(a.archive,'r:gz') as tar:
 for member in tar.getmembers():
  assert member.isfile() and not member.issym() and not member.islnk()
  assert (a.destination/member.name).resolve().is_relative_to(a.destination.resolve())
 tar.extractall(a.destination)
subprocess.run([sys.executable,'experiments/router_trace_task05/scripts/verify_restored.py',str(a.destination),'--out',str(a.report),'--workers',str(a.workers)],check=True)
report=json.loads(a.report.read_text());report.update(archive_sha256=h,archive_bytes=receipt['bytes'],archive=str(a.archive.resolve()),source_preserved=True)
a.report.write_text(json.dumps(report,indent=2)+'\n')

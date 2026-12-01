"""Independent SHA + complete per-batch semantic/NPZ validation after transfer."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path.cwd()))
from benchmarks.router_trace.artifacts import validate_batch

def one(path):
 report=validate_batch(Path(path),require_checkpoint=True)
 return dict(path=str(path),report=report)

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args();assert not a.out.exists()
 start=time.perf_counter();m=json.loads((a.root/'export-sha256.json').read_text())
 for rel,want in m['files'].items():
  f=a.root/rel;assert f.resolve().is_relative_to(a.root.resolve()) and f.is_file();assert hashlib.sha256(f.read_bytes()).hexdigest()==want,rel
 run=a.root/'results/repeat-000';commits=sorted(run.rglob('COMMITTED.json'));assert len(commits)==m['committed_batches']
 plan=json.loads((run/'plan.json').read_text());expected={(b['repeat_id'],b['batch_id']):b for b in plan['batches']};actual={}
 prompts=json.loads((run/'prompt_manifest.json').read_text())['prompts']
 for pth in commits:
  meta=json.loads((pth.parent/'manifest.json').read_text());key=(meta['repeat_id'],meta['batch_id']);assert key in expected and key not in actual
  assert meta['input_prompt_ids']==[prompts[i]['prompt_id'] for i in expected[key]['prompt_indices']]
  assert meta['run_hash']==plan['run_hash'];actual[key]=pth
 if not m['partial']:assert set(actual)==set(expected) and len(actual)==380
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  reports=list(pool.map(one,[str(p.parent) for p in commits]))
 result=dict(passed=True,partial=m['partial'],hashed_files=len(m['files']),batches=len(reports),parquet_files=len(list(run.rglob('*.parquet'))),npz_files=len(list(run.rglob('*.npz'))),wall_seconds=time.perf_counter()-start,source=str(a.root),validation=reports)
 a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='validation'}))
if __name__=='__main__':main()

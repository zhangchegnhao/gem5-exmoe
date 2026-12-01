"""Validate and analyze one complete repeat; no prediction or scheduling.
Default scope excludes terminal probes. All time series retain batch identity.
"""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import pyarrow.parquet as pq
from benchmarks.router_trace.artifacts import validate_batch
from benchmarks.router_trace.common import sha256,write_json

p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True)
p.add_argument('--full-validation',action='store_true');p.add_argument('--pilot-smoke',action='store_true',help='only for analysis script smoke; not formal acceptance')
a=p.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
start=time.perf_counter();plan=json.loads((a.run/'plan.json').read_text());done=json.loads((a.run/'COMPLETED.json').read_text())
expected={(b['repeat_id'],b['batch_id']):b for b in plan['batches']}
assert len(expected)==len(plan['batches'])==done['batch_count']
assert set(b['repeat_id'] for b in plan['batches'])=={0}
if not a.pilot_smoke:assert len(expected)==380
assert done['run_hash']==plan['run_hash']
commits=sorted(a.run.rglob('COMMITTED.json'));assert len(commits)==len(expected)
assert set(done['batches'])=={str(p.parent.relative_to(a.run)) for p in commits}
inputs=json.loads((a.run/'prompt_manifest.json').read_text())['prompts']
groups={};batch_records=[];seen=set();replay_rows=[];total_rows=Counter()
for commit in commits:
 path=commit.parent;m=json.loads((path/'manifest.json').read_text());key=(m['repeat_id'],m['batch_id']);assert key in expected and key not in seen;seen.add(key)
 b=expected[key]['batch_size'];assert m['initial_batch_size']==b and m['run_hash']==plan['run_hash']
 prompt_ids=[inputs[i]['prompt_id'] for i in expected[key]['prompt_indices']];assert m['input_prompt_ids']==prompt_ids
 # Hash every committed file even when full semantic validation has just run elsewhere.
 for rel,want in json.loads(commit.read_text())['files'].items():assert sha256(path/rel)==want, str(path/rel)
 validation=validate_batch(path,require_checkpoint=True) if a.full_validation else json.loads((path/'validation/report.json').read_text())
 assert validation['passed'] and validation['layers']==24
 g=groups.setdefault(b,dict(batch_count=0,units=0,cells=0,active_sum=0,zeros=0,hist=np.zeros(b+1,dtype=np.int64),layer_active=np.zeros(24,dtype=np.int64),layer_zero=np.zeros(24,dtype=np.int64),normal_input_tokens=0,after_eos_inputs=0,generated_tokens=0,after_eos_outputs=0,eos_requests=0,timings=Counter(),rows=Counter(),peak_allocated=0,peak_reserved=0,parquet_bytes=0,npz_bytes=0,total_bytes=0))
 with np.load(path/'stats/load_tensor.npz',allow_pickle=False) as z:
  load=z['load'].copy();steps=z['decode_steps'].copy();mask=~z['terminal_probe'];normal=load[mask].astype(np.int64)
  assert load.dtype==np.uint8 and load.shape[1:]==(24,60)
  assert np.array_equal(z['layer_ids'],np.arange(24)) and np.array_equal(z['expert_ids'],np.arange(60))
  assert np.all(load.astype(np.int64).sum(-1)==b*4) and np.all(load<=b)
  assert str(z['batch_id'])==m['batch_id'] and int(z['repeat_id'])==0
  if not a.pilot_smoke:assert load.shape==(128,24,60) and mask.sum()==127 and np.array_equal(steps,np.arange(1,129))
  active=(normal>0).sum(-1);zero=(normal==0)
  g['batch_count']+=1;g['units']+=active.size;g['cells']+=normal.size;g['active_sum']+=int(active.sum());g['zeros']+=int(zero.sum())
  g['layer_active']+=active.sum(0);g['layer_zero']+=zero.sum((0,2));g['hist']+=np.bincount(normal.ravel(),minlength=b+1)
  for i,t in enumerate(steps[mask]):replay_rows.append(dict(repeat_id=0,batch_size=b,batch_id=m['batch_id'],layer_id=0,expert_id=0,decode_step=int(t),token_load=int(normal[i,0,0]),active_batch_size=b,terminal_probe=False))
  if g['batch_count']==1:
   np.savez_compressed(a.out/f'heatmap-bs{b:03d}-layer0.npz',load=normal[:,0,:].T,steps=steps[mask],experts=np.arange(60),batch_id=np.asarray(m['batch_id']),prompt_ids=np.asarray(prompt_ids),repeat_id=np.asarray(0),layer_id=np.asarray(0))
 tokens=pq.ParquetFile(path/'traces/tokens.parquet').read().to_pylist();requests=pq.ParquetFile(path/'traces/requests.parquet').read().to_pylist()
 normal_tokens=[r for r in tokens if not r['terminal_probe']]
 g['normal_input_tokens']+=len(normal_tokens);g['after_eos_inputs']+=sum(r['after_eos'] for r in normal_tokens)
 g['generated_tokens']+=sum(r['generated_token_count'] for r in requests)
 g['after_eos_outputs']+=sum(r['generated_token_count']-r['first_eos_position'] for r in requests if r['first_eos_position'] is not None)
 g['eos_requests']+=sum(r['first_eos_position'] is not None for r in requests)
 for k,v in m['timings'].items():
  if isinstance(v,int):g['timings'][k]+=v
 for k in ['artifact_write_wall_ns','aggregation_validation_wall_ns','artifact_verify_wall_ns','artifact_hash_wall_ns','decode_and_capture_wall_ns']:g['timings'][k]+=m[k]
 g['peak_allocated']=max(g['peak_allocated'],m['memory']['peak_allocated_bytes']);g['peak_reserved']=max(g['peak_reserved'],m['memory']['peak_reserved_bytes'])
 g['rows'].update(m['rows']);total_rows.update(m['rows'])
 g['parquet_bytes']+=sum(p.stat().st_size for p in path.rglob('*.parquet'));g['npz_bytes']+=(path/'stats/load_tensor.npz').stat().st_size;g['total_bytes']+=sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
 # Normalize only identity when comparing future deterministic repeats; weights/order remain exact.
 raw=pq.ParquetFile(path/'traces/raw_routes/part-00000.parquet').read().to_pylist()
 canonical_routes=[{k:v for k,v in r.items() if k not in ('experiment_id','repeat_id','mode','batch_id')} for r in raw]
 route_hash=hashlib.sha256(json.dumps(canonical_routes,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 batch_records.append(dict(batch_id=m['batch_id'],batch_size=b,repeat_id=0,prompt_ids=prompt_ids,normal_steps=int(mask.sum()),normalized_route_sha256=route_hash,load_sha256=hashlib.sha256(load.tobytes()).hexdigest(),generated_sha256=hashlib.sha256(json.dumps([r['generated_token_ids'] for r in requests]).encode()).hexdigest(),validation=validation,attempt=str(path.relative_to(a.run))))
 print(json.dumps(dict(checked=len(batch_records),total=len(expected),batch=m['batch_id'])),flush=True)
summary=[]
for b,g in sorted(groups.items()):
 n=g['batch_count'];den=g['units']//24
 summary.append(dict(batch_size=b,batches=n,normal_layer_step_units=g['units'],load_cells=g['cells'],mean_active_experts=g['active_sum']/g['units'],zero_load_fraction=g['zeros']/g['cells'],load_histogram=[dict(load=i,count=int(v),fraction=int(v)/g['cells']) for i,v in enumerate(g['hist'])],layer_statistics=[dict(layer_id=i,mean_active_experts=float(g['layer_active'][i]/den),zero_load_fraction=float(g['layer_zero'][i]/(den*60))) for i in range(24)],normal_input_tokens=g['normal_input_tokens'],after_eos_inputs=g['after_eos_inputs'],after_eos_input_fraction=g['after_eos_inputs']/g['normal_input_tokens'],generated_tokens=g['generated_tokens'],after_eos_outputs=g['after_eos_outputs'],after_eos_output_fraction=g['after_eos_outputs']/g['generated_tokens'],eos_requests=g['eos_requests'],timings_ns=dict(g['timings']),mean_timings_seconds={k:v/n/1e9 for k,v in g['timings'].items()},peak_allocated_bytes=g['peak_allocated'],peak_reserved_bytes=g['peak_reserved'],rows=dict(g['rows']),parquet_bytes=g['parquet_bytes'],npz_bytes=g['npz_bytes'],batch_artifact_bytes=g['total_bytes']))
if not a.pilot_smoke:
 assert {b:g['batch_count'] for b,g in groups.items()}=={1:256,4:64,8:32,16:16,32:8,64:4}
 assert total_rows['raw']==18874368 and total_rows['aggregate']==70041600
 assert total_rows['shared']==4718592 and total_rows['shared_load']==1167360
with (a.out/'expert-layer0-expert0-by-batch.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(replay_rows[0]));w.writeheader();w.writerows(replay_rows)
write_json(a.out/'summary.json',dict(passed=True,scope='pilot_analysis_script_smoke' if a.pilot_smoke else 'formal_repeat000',run_hash=plan['run_hash'],batch_count=len(batch_records),probe_excluded_from_statistics=True,groups=summary,total_rows=dict(total_rows),analysis_wall_seconds=time.perf_counter()-start,full_semantic_validation_this_pass=a.full_validation))
write_json(a.out/'batch-fingerprints.json',dict(repeat_id=0,policy='deterministic repeat comparison only; not independent samples',batches=batch_records))
print('Analysis complete',flush=True)

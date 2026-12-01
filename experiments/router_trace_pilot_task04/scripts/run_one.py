"""One explicitly selected Pilot batch using the existing CLI. No full matrix."""
import argparse,json,os,resource,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('stage',choices=['short','capacity','standard128','natural128','overhead']);p.add_argument('batch',type=int,choices=[1,4,8,16,32,64]);p.add_argument('--allocator-expandable',action='store_true');a=p.parse_args()
base=Path('/data/router-task04');workspace=base/'workspace'
config_stage='capacity' if a.stage=='overhead' else a.stage
config_folder='allocator-expandable-v1/' if a.allocator_expandable else ''
config=workspace/f'experiments/router_trace_pilot_task04/config/{config_folder}{config_stage}-bs-{a.batch:03d}.json'
c=json.loads(config.read_text())
if not a.allocator_expandable:
    assert not os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), 'default run must not inherit allocator override'
assert c['backend']=='qwen' and c['purpose']!='full' and c['repeats']==1 and c['max_batches_per_size']==1 and c['batch_sizes']==[a.batch]
if a.stage=='overhead':assert a.batch in [1,64]
if a.stage=='standard128':assert a.batch==1
if a.stage=='natural128':assert a.batch==4 and a.allocator_expandable
variant='allocator-expandable-v1' if a.allocator_expandable else 'default'
result_root=base/'results'/variant if a.allocator_expandable else base/'results'
out=result_root/f'{a.stage}-bs-{a.batch:03d}';out.parent.mkdir(exist_ok=True,parents=True)
assert not out.exists(),'new Pilot output required'
command=[sys.executable,'-m','benchmarks.router_trace.cli','run','--config',str(config),
         '--prompts',str(workspace/'experiments/router_trace_workload_v1/frozen/prompt_manifest.json'),
         '--model-dir',str(base/'models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9'),'--out',str(out)]
if a.stage=='overhead':command.append('--measure-overhead')
print(json.dumps(dict(command=command,full_matrix=False)),flush=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
if a.allocator_expandable:env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
start=time.perf_counter_ns()
result=subprocess.run(command,cwd=workspace,env=env)
report=dict(variant=variant,allocator_config=env.get('PYTORCH_CUDA_ALLOC_CONF','default'),stage=a.stage,batch_size=a.batch,command=command,exit_code=result.returncode,
            wall_ns=time.perf_counter_ns()-start,child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
(base/f'logs/{variant}-{a.stage}-bs-{a.batch:03d}-process.json' if a.allocator_expandable else base/f'logs/{a.stage}-bs-{a.batch:03d}-process.json').write_text(json.dumps(report,indent=2))
(out/'launch-environment.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
raise SystemExit(result.returncode)

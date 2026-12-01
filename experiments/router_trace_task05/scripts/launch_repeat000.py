"""Default is plan-only. --execute requires recorded human approval AND live gates.
Does not authorize itself. Never starts repeats 1/2. No existing data deletion.
"""
import argparse
from datetime import datetime,timezone
import json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from benchmarks.router_trace.common import digest,sha256,source_files,ROOT,write_json
from benchmarks.router_trace.inputs import load_config,load_prompts,plan_batches

p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--authorization',type=Path)
a=p.parse_args();task=Path.cwd()/'experiments/router_trace_task05'
config=task/'config/repeat000.json';prompts=Path.cwd()/'experiments/router_trace_workload_v1/frozen/prompt_manifest.json'
output=Path('/data/router-task05/results/repeat-000');model=Path('/data/router-task04/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9')
c=load_config(config);inputs=load_prompts(prompts,c);batches=[b for b in plan_batches(c,inputs) if b['repeat_id']==0]
sources={str(f.relative_to(ROOT.parent)):sha256(f) for f in source_files()}
contract=dict(config=c,prompt_manifest_sha256=sha256(prompts),batches=batches,source_sha256=sources,measure_overhead=False,repeat_execution='separate_process')
expected=json.loads((task/'config/expected-runtime.json').read_text());assert digest(contract)==expected['run_hash'],'frozen run contract changed'
assert len(batches)==380
command=[sys.executable,'-m','benchmarks.router_trace.cli','run','--config',str(config),'--prompts',str(prompts),'--model-dir',str(model),'--repeat-id','0','--out',str(output)]
if a.resume:command.append('--resume')
print(json.dumps(dict(mode='execute_requested' if a.execute else 'plan_only',command=command,run_hash=expected['run_hash'],batch_count=380)),flush=True)
if not a.execute:raise SystemExit(0)
assert a.authorization is not None,'explicit recorded human authorization required; this program cannot grant it'
auth=json.loads(a.authorization.read_text());now=datetime.now(timezone.utc)
assert auth['approved'] is True and auth['repeat_id']==0 and auth['run_hash']==expected['run_hash']
assert auth['human_authorization_reference'].strip()
assert datetime.fromisoformat(auth['approved_at_utc'])<=now<datetime.fromisoformat(auth['valid_until_utc'])
b=auth['budget']
assert b['user_confirmed_sufficient'] is True and b['human_budget_reference'].strip()
assert b['execution_cap_hours']==6, 'reviewed repeat-000 execution window is six hours'
# Price and accrued charge are unknown; do not invent monetary values.
receipt=json.loads((task/'checks/local-readiness.json').read_text());assert receipt['passed'] and receipt['pilot_backup_hash_valid']
assert receipt['backup_available_bytes']>=30*2**30
assert 0<=(now-datetime.fromisoformat(receipt['timestamp_utc'])).total_seconds()<86400,'local backup readiness expired'
assert (output/'plan.json').exists() if a.resume else not output.exists()
stamp=now.strftime('%Y%m%dT%H%M%SZ');base=Path('/data/router-task05');logdir=base/'logs';logdir.mkdir(parents=True,exist_ok=True)
log=logdir/f'launch-{stamp}.log';assert not log.exists()
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
preflight=base/'checks'/f'launch-{stamp}'
budget_started=time.perf_counter()
budget_seconds=b['execution_cap_hours']*3600
with log.open('x') as stream:
    subprocess.run([sys.executable,str(task/'scripts/preflight.py'),'--out',str(preflight)],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    assert json.loads((preflight/'preflight.json').read_text())['technical_passed']
    write_json(logdir/f'authorization-{stamp}.json',auth)
    write_json(logdir/f'launch-{stamp}.json',dict(command=command,run_hash=expected['run_hash'],authorization_sha256=sha256(a.authorization),allocator=env['PYTORCH_CUDA_ALLOC_CONF'],repeat_id=0,started_utc=datetime.now(timezone.utc).isoformat(),execution_cap_seconds=budget_seconds))
    start=time.perf_counter();timeout=budget_seconds-(start-budget_started)
    assert timeout>0, 'budget exhausted during preflight'
    telemetry_file=(logdir/f'gpu-{stamp}.csv').open('x')
    telemetry=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,uuid,name,memory.used,memory.free,utilization.gpu,power.draw','--format=csv','-lms','1000'],stdout=telemetry_file,stderr=stream)
    try:
        result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    except subprocess.TimeoutExpired:
        write_json(logdir/f'budget-stop-{stamp}.json',dict(status='deadline_reached',elapsed_seconds=time.perf_counter()-start,committed_batches_preserved=True,instance_still_running=True))
        raise
    finally:
        telemetry.terminate();telemetry.wait();telemetry_file.close()
    write_json(logdir/f'exit-{stamp}.json',dict(exit_code=result.returncode,elapsed_seconds=time.perf_counter()-start,finished_utc=datetime.now(timezone.utc).isoformat(),next_repeat_started=False))
    assert result.returncode==0,'collection failed; retain all attempts and investigate before --resume'
    remaining=budget_seconds-(time.perf_counter()-budget_started)
    assert remaining>0, 'collection completed but acceptance needs a new budget; no next repeat'
    subprocess.run([sys.executable,'-m','benchmarks.router_trace.cli','validate',str(output),'--require-checkpoint'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=remaining)
write_json(logdir/f'accepted-cli-{stamp}.json',dict(passed=True,finished_utc=datetime.now(timezone.utc).isoformat(),scope='380 batch CLI validation; analysis and independent backup pending'))
print('repeat-000 finished; stop for data analysis, backup recovery and separate repeat-001 authorization')

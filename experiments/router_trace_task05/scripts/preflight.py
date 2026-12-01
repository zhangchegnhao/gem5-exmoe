"""Live preflight only: small existing CUDA/SDPA check; never loads model weights.
Static snapshot inspection hashes weights on CPU. Does not run any trace batch.
"""
import argparse
from datetime import datetime,timezone
import json,os,subprocess,sys
import importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from benchmarks.router_trace.common import sha256,write_json,source_files,ROOT
from benchmarks.router_trace.server import check_environment,inspect_snapshot

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
p.add_argument('--result-filesystem',type=Path,default=Path('/data'))
p.add_argument('--model-dir',type=Path,default=Path('/data/router-task04/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9'))
a=p.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
task=Path.cwd()/'experiments/router_trace_task05';errors=[];checks={}
def check(name,action):
    try:
        value=action();checks[name]=dict(passed=True,result=value)
    except Exception as exc:
        checks[name]=dict(passed=False,error=str(exc));errors.append(name)
def environment():
    e=check_environment(True);write_json(a.out/'environment.json',e)
    assert e['passed'],e['errors']
    assert e['gpu']['name']=='NVIDIA A100-SXM4-80GB'
    assert e['torch']=='2.5.1+cu121' and e['transformers']=='4.46.3' and e['cuda_runtime']=='12.1'
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True'
    return dict(allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],gpu=e['gpu'],torch=e['torch'],transformers=e['transformers'],cuda=e['cuda_runtime'])
def gpu_free():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,memory.free,memory.used,driver_version,mig.mode.current','--format=csv'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    (a.out/'gpu.txt').write_text(output+'\n'+processes)
    # Run BEFORE CUDA initialization: nvidia-smi reports host PIDs in containers.
    foreign=[line for line in processes.splitlines() if line.strip()]
    assert not foreign,foreign
    fields=output.splitlines()[1].split(',');assert fields[6].strip()=='Disabled', 'MIG must be disabled'
    free=int(fields[3].strip().split()[0])*2**20
    assert free>=65*2**30, f'less than 65 GiB free before loading: {free}'
    return dict(free_bytes=free,foreign_processes=foreign)
check('gpu_free',gpu_free)
check('environment',environment)
def disk():
    st=os.statvfs(a.result_filesystem);free=st.f_bavail*st.f_frsize
    write_json(a.out/'disk.json',dict(path=str(a.result_filesystem.resolve()),available_bytes=free,required_bytes=30*2**30,passed=free>=30*2**30))
    assert free>=30*2**30,f'{free/2**30:.3f} GiB available < 30 GiB'
    return dict(available_bytes=free)
check('disk_30_gib',disk)
def snapshot():
    actual=inspect_snapshot(a.model_dir);write_json(a.out/'model.json',actual)
    expected=json.loads((task/'config/expected-model.json').read_text())
    for key in ['model_id','revision','config_sha256','tokenizer_files_sha256','weight_files_sha256','index_sha256']:
        assert actual[key]==expected[key],key
    return dict(all_weight_and_tokenizer_hashes_match_pilot=True)
check('model_snapshot_sha256',snapshot)
def workload():
    r=subprocess.run([sys.executable,'experiments/router_trace_workload_v1/scripts/verify_bundle.py'],capture_output=True,text=True)
    (a.out/'workload.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
    r=subprocess.run([sys.executable,str(task/'scripts/prepare_plan.py'),'--out',str(a.out/'frozen-batch-plan.json')],capture_output=True,text=True)
    (a.out/'plan-check.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
    return dict(bundle_verified=True,all_six_batch_manifests_match=True)
check('workload_and_batches',workload)
def source():
    from benchmarks.router_trace.adapter import instrumented_forward
    instrumented_forward()  # exact Transformers modeling source guard; no model instance
    expected=json.loads((task/'config/expected-runtime.json').read_text())['source_sha256']
    actual={str(f.relative_to(ROOT.parent)):sha256(f) for f in source_files()}
    assert actual==expected,'runtime source differs from accepted candidate'
    r=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    assert r.returncode==0,r.stdout+r.stderr
    versions={}
    for lock in ['requirements.lock','requirements-cuda.lock']:
        for line in (ROOT/lock).read_text().splitlines():
            if '==' in line and not line.startswith('#'):
                name,version=line.split('==');found=importlib.metadata.version(name)
                assert found==version, f'{name}: {found} != {version}'
                versions[name]=found
    return dict(files=len(actual),pip_check=r.stdout.strip(),locked_versions=versions)
check('source_and_dependencies',source)
write_json(a.out/'preflight.json',dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),technical_passed=not errors,checks=checks,failed_checks=errors,formal_collection_started=False,model_loaded=False,authorization='NOT granted; human budget and launch approval are separate gates'))
print(json.dumps(dict(technical_passed=not errors,failed_checks=errors,out=str(a.out))))
raise SystemExit(bool(errors))

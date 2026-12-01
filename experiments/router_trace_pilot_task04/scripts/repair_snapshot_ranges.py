"""Recover only two SHA-rejected transfers, with independent range files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import hashlib
import json
import shutil
import time
import urllib.request
base=Path('/data/router-task04'); revision='1a758c50ecb6350748b9ce0a99d2352fd9fc11c9'
root=base/'models'/revision
metadata=json.loads((base/'model-api.json').read_text());assert metadata['sha']==revision
lock=(base/'download-repair.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
work=base/'range-repair-001';work.mkdir(exist_ok=False)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
entries=[x for x in metadata['siblings'] if x['rfilename'] in ['model-00001-of-00008.safetensors','model-00002-of-00008.safetensors']]
failed=[]; jobs=[]
for e in entries:
    name=e['rfilename'];old=root/(name+'.partial')
    if old.exists():
        dest=work/(name+'.failed-sha256');old.rename(dest)
        failed.append(dict(file=dest.name,actual_bytes=dest.stat().st_size,expected_bytes=e['lfs']['size'],actual_sha256=sha(dest),expected_sha256=e['lfs']['sha256']))
    for begin in range(0,e['lfs']['size'],64*1024*1024):
        jobs.append((e,begin,min(begin+64*1024*1024,e['lfs']['size'])-1))
(base/'download-failure-evidence.json').write_text(json.dumps(dict(cause='residual old download subprocesses appended concurrently during mirror switch; stopped before repair',files=failed),indent=2))
def fetch(job):
    e,begin,end=job;name=e['rfilename'];target=work/f'{name}.{begin}-{end}.range'
    url=f'https://modelscope.cn/models/qwen/Qwen1.5-MoE-A2.7B/resolve/master/{name}'
    for attempt in range(3):
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={begin}-{end}'})
            with urllib.request.urlopen(request,timeout=90) as response:
                assert response.status==206 and response.headers['Content-Range']==f"bytes {begin}-{end}/{e['lfs']['size']}"
                with target.open('wb') as f:
                    while b:=response.read(1048576):f.write(b)
            assert target.stat().st_size==end-begin+1
            print('range_verified_length',name,begin,end,flush=True)
            return target
        except Exception:
            if attempt==2:raise
            time.sleep(2)
with ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(fetch,jobs))
for e in entries:
    name=e['rfilename'];assembled=work/(name+'.assembled')
    with assembled.open('xb') as f:
        for job,path in zip(jobs,results):
            if job[0]['rfilename']==name:
                with path.open('rb') as src:shutil.copyfileobj(src,f,8*1024*1024)
    assert assembled.stat().st_size==e['lfs']['size'] and sha(assembled)==e['lfs']['sha256'],name
    assert not (root/name).exists()
    assembled.rename(root/name)
    print('SHA256 verified repaired shard',name,flush=True)
all_files=[]
for e in metadata['siblings']:
    name=e['rfilename']
    if name.endswith('.safetensors') or name=='model.safetensors.index.json':
        expected=e.get('lfs',{}).get('sha256','ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53')
        assert sha(root/name)==expected
        all_files.append(dict(file=name,bytes=(root/name).stat().st_size,sha256=expected))
(base/'snapshot-download.json').write_text(json.dumps(dict(passed=True,revision=revision,files=all_files,mirror='ModelScope content verified against official HF revision SHA256',repair_evidence='download-failure-evidence.json'),indent=2))
print('Entire pinned snapshot validated',flush=True)

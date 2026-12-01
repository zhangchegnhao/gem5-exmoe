"""Task04 server-only pinned download with LFS SHA256 validation, no model load."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import time

base = Path('/data/router-task04')
revision = '1a758c50ecb6350748b9ce0a99d2352fd9fc11c9'
metadata = json.loads((base/'model-api.json').read_text())
assert metadata['sha'] == revision
out = base/'models'/revision
out.mkdir(parents=True, exist_ok=True)
for p in (base/'workspace/experiments/router_trace_workload_v1/tokenizer').iterdir():
    if p.is_file() and not (out/p.name).exists():
        shutil.copyfile(p, out/p.name)
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()
def fetch(entry):
    name=entry['rfilename']
    expected=entry.get('lfs',{}).get('sha256')
    if name == 'model.safetensors.index.json':
        expected='ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53'
    final=out/name; part=out/(name+'.partial')
    start=time.monotonic()
    if not final.exists():
        print('Downloading',name,flush=True)
        url=f'https://modelscope.cn/models/qwen/Qwen1.5-MoE-A2.7B/resolve/master/{name}'
        subprocess.run(['curl','-fL','-sS','--retry','2','--connect-timeout','20','--speed-time','60','--speed-limit','1024','-C','-','-o',str(part),url],check=True)
        assert hash_file(part)==expected, 'SHA256 mismatch: '+name
        part.rename(final)
    assert hash_file(final)==expected, name
    result=dict(file=name,bytes=final.stat().st_size,sha256=expected,wall_seconds=time.monotonic()-start)
    print(json.dumps(result),flush=True)
    return result
entries=[x for x in metadata['siblings'] if x['rfilename'].endswith('.safetensors') or x['rfilename']=='model.safetensors.index.json']
with ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(fetch,entries))
(base/'snapshot-download.json').write_text(json.dumps(dict(revision=revision,mirror='modelscope.cn; bytes pinned to HF revision LFS SHA256',metadata_sha256=hash_file(base/'model-api.json'),files=results,passed=True),indent=2))

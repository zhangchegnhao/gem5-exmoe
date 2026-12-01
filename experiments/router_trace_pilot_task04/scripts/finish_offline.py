"""Reuse complete verified wheels; finish original lock without network."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,time
base=Path('/data/router-task04')
expected=json.loads((base/'wheel-cache-sha256.json').read_text())
out=base/'offline-wheels';out.mkdir(exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
paths=list((base/'wheels').glob('*.whl'))+list((base/'wheel-cache').glob('*.whl'))+list(Path('/tmp').glob('pip-unpack-*/*.whl'))
for p in paths:
    if p.name in expected and not (out/p.name).exists() and sha(p)==expected[p.name]:
        os.link(p,out/p.name)
missing=[name for name in expected if not (out/name).exists()]
print(json.dumps(dict(verified=len(expected)-len(missing),missing=missing)),flush=True)
if missing:raise SystemExit(2)
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        v=p.read_bytes().split(b'\0')
        if len(v)>4 and v[0]==b'/opt/router-trace-venv/bin/python' and v[1:4]==[b'-m',b'pip',b'install']:
            pid=int(p.parent.name);os.kill(pid,signal.SIGTERM)
            for _ in range(100):
                if not Path(f'/proc/{pid}').exists():break
                time.sleep(.1)
            else:raise RuntimeError('old pip still active')
    except (FileNotFoundError,ProcessLookupError):pass
(base/'offline-wheel-validation.json').write_text(json.dumps(dict(passed=True,files=expected),indent=2))
subprocess.run(['/opt/router-trace-venv/bin/python','-m','pip','install','--no-index','--find-links',str(out),'-r','benchmarks/router_trace/requirements-cuda.lock'],cwd=base/'workspace',check=True)
subprocess.run(['/opt/router-trace-venv/bin/python','-m','pip','check'],check=True)

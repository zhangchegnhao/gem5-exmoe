#!/usr/bin/env bash
set -euo pipefail
mkdir -p /data/router-task04/wheels
python3 - <<'PY'
from pathlib import Path
import os,signal,shutil
found=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        v=p.read_bytes().split(b'\0')
        if len(v)>4 and v[0]==b'/opt/router-trace-venv/bin/python' and v[1:4]==[b'-m',b'pip',b'install']:
            found.append(int(p.parent.name))
    except FileNotFoundError: pass
for pid in found:
    os.kill(pid,signal.SIGSTOP)
parts=list(Path('/tmp').glob('pip-unpack-*/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl'))
dest=Path('/data/router-task04/wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl')
if parts and not dest.exists():
    shutil.copyfile(max(parts,key=lambda p:p.stat().st_size),dest)
for pid in found:
    os.kill(pid,signal.SIGTERM)
    os.kill(pid,signal.SIGCONT)
print('Preserved wheel prefix; stopped only task-specific pip process',flush=True)
PY
curl -fLsS --retry 2 --connect-timeout 20 --speed-time 60 --speed-limit 1024 -C - -o /data/router-task04/wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl https://mirrors.aliyun.com/pytorch-wheels/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl
python3 - <<'PY'
import hashlib,json
from pathlib import Path
p=Path('/data/router-task04/wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl')
h=hashlib.sha256()
with p.open('rb') as f:
    for b in iter(lambda:f.read(8388608),b''): h.update(b)
assert h.hexdigest()=='92af92c569de5da937dd1afb45ecfdd598ec1254cf2e49e3d698cb24d71aae14'
Path('/data/router-task04/torch-wheel-validation.json').write_text(json.dumps(dict(passed=True,sha256=h.hexdigest(),bytes=p.stat().st_size,source='official SHA256 verified, Aliyun mirror resume')))
PY
/opt/router-trace-venv/bin/python -m pip install --no-deps /data/router-task04/wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl
cd /data/router-task04/workspace
PIP_NO_CACHE_DIR=1 /opt/router-trace-venv/bin/python -m pip install -r benchmarks/router_trace/requirements-cuda.lock
/opt/router-trace-venv/bin/python -m pip check

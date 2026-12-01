"""Resume exact official wheel with bounded parallel HTTP ranges and full SHA."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import signal
import urllib.request
import json
base=Path('/data/router-task04')
wheel=base/'wheels/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl'
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args=p.read_bytes().split(b'\0')
        if args[0]==b'curl' and str(wheel).encode() in args:
            os.kill(int(p.parent.name),signal.SIGTERM)
    except (FileNotFoundError,ProcessLookupError): pass
size=780429430
start=wheel.stat().st_size
assert start<=size
ranges=[(a,min(a+16*1024*1024,size)-1) for a in range(start,size,16*1024*1024)]
url='https://mirrors.aliyun.com/pytorch-wheels/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl'
def fetch(pair):
    a,b=pair;p=base/'wheels'/f'range-{a}-{b}.part'
    req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'})
    with urllib.request.urlopen(req,timeout=60) as response:
        assert response.status==206 and response.headers['Content-Range']==f'bytes {a}-{b}/{size}'
        with p.open('wb') as f:
            while block:=response.read(1048576):f.write(block)
    assert p.stat().st_size==b-a+1
    print('range_complete',a,b,flush=True)
    return p
with ThreadPoolExecutor(max_workers=6) as pool:
    parts=list(pool.map(fetch,ranges))
with wheel.open('ab') as f:
    for p in parts:
        with p.open('rb') as src:
            while block:=src.read(1048576):f.write(block)
h=hashlib.sha256()
with wheel.open('rb') as f:
    for block in iter(lambda:f.read(8388608),b''):h.update(block)
assert h.hexdigest()=='92af92c569de5da937dd1afb45ecfdd598ec1254cf2e49e3d698cb24d71aae14'
(base/'torch-wheel-validation.json').write_text(json.dumps(dict(passed=True,sha256=h.hexdigest(),bytes=wheel.stat().st_size,source='Aliyun bounded ranges; official PyTorch SHA256 verified')))
print('Official wheel verified',flush=True)

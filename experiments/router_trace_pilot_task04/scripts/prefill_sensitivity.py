"""BS1 real-checkpoint chunk256 versus unchunked prefill sensitivity diagnostic.

This does not change the frozen experiment protocol or claim bitwise equivalence
between different GEMM/attention shapes. Both use last-token logits only.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import json
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from benchmarks.router_trace.models import load_qwen, seed_all
from benchmarks.router_trace.collector import Collector
from benchmarks.router_trace.adapter import Adapter
from benchmarks.router_trace.decode import DecodeOptions, run_decode
from benchmarks.router_trace.common import read_json, write_json

p=argparse.ArgumentParser()
p.add_argument('--model-dir',type=Path,required=True)
p.add_argument('--prompts',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--repeatability',action='store_true')
a=p.parse_args()
assert not a.out.exists()
seed_all(20261130)
model,_=load_qwen(a.model_dir)
prompt=dict(read_json(a.prompts)['prompts'][0],request_id='sensitivity-0')
records=[]
for chunk in ([256,2048,256,2048] if a.repeatability else [256,2048]):
    logits=[]
    hook=model.register_forward_hook(lambda m,args,out:logits.append(out.logits.detach().float().cpu()))
    collector=Collector(True,audit=False)
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]), Adapter(model,collector):
            result=run_decode(model,[prompt],collector,DecodeOptions(output_tokens=4,terminal_probe=True,prefill_chunk=chunk))
    finally:
        hook.remove()
    records.append((logits[result['prefill']['forward_count']-1:], result))
x,y=records[:2]
assert len(x[0])==len(y[0])==5
comparisons=[]
for i,(before,after) in enumerate(zip(x[0],y[0])):
    d=(before-after).abs()
    comparisons.append(dict(position=i,max_abs=float(d.max()),mean_abs=float(d.mean()),exact=torch.equal(before,after),argmax_equal=bool(torch.equal(before.argmax(-1),after.argmax(-1)))))
def selections(r):
    return [(z['decode_step'],z['layer_id'],z['request_id'],z['route_slot'],z['expert_id']) for z in r['raw']]
repeat_checks=[]
if a.repeatability:
    for first,again,chunk in [(records[0],records[2],256),(records[1],records[3],2048)]:
        equal=(all(torch.equal(u,v) for u,v in zip(first[0],again[0])) and first[1]['raw']==again[1]['raw'] and first[1]['requests']==again[1]['requests'])
        repeat_checks.append(dict(prefill_chunk=chunk,logits_routes_and_tokens_exact=equal))
        assert equal, 'same-shape repeatability failure'
per_layer=[]
for layer in range(24):
    left=[r for r in x[1]['raw'] if r['layer_id']==layer]
    right=[r for r in y[1]['raw'] if r['layer_id']==layer]
    per_layer.append(dict(layer_id=layer,slots=len(left),different_expert_slots=sum(u['expert_id']!=v['expert_id'] for u,v in zip(left,right)),different_execution_weights=sum(u['routing_weight']!=v['routing_weight'] for u,v in zip(left,right))))
write_json(a.out,dict(completed=True,repeatability=repeat_checks,route_differences_by_layer=per_layer,model_revision='1a758c50ecb6350748b9ce0a99d2352fd9fc11c9',
                     protocol_prefill_chunk=256,comparison_prefill_chunk=2048,batch_size=1,prompt_length=2048,
                     comparisons=comparisons,generated_ids_equal=x[1]['requests']==y[1]['requests'],
                     route_selections_exact=selections(x[1])==selections(y[1]),
                     raw_routes_exact_ignoring_prefill_forward_ids=[{k:v for k,v in z.items() if k!='forward_id'} for z in x[1]['raw']]==[{k:v for k,v in z.items() if k!='forward_id'} for z in y[1]['raw']],
                     policy='sensitivity only: chunk256 remains frozen; BF16 shape-dependent differences are reported, never silently change protocol'))

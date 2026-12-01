"""GPU state-machine diagnostic: actual checkpoint routes, FORCED EOS inputs.

Uses four frozen 2048-token prompts, with extra masked left padding. This is
separate from the autoregressive performance workload and never pooled into it.
"""
import argparse
from datetime import datetime, timezone
from dataclasses import asdict
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path.cwd()))
from torch.nn.attention import sdpa_kernel, SDPBackend
from benchmarks.router_trace.models import load_qwen, seed_all
from benchmarks.router_trace.adapter import Adapter, inventory
from benchmarks.router_trace.collector import Collector
from benchmarks.router_trace.decode import DecodeOptions, run_decode
from benchmarks.router_trace.artifacts import write_batch, validate_batch
from benchmarks.router_trace.common import read_json, write_json, require, digest

p=argparse.ArgumentParser()
p.add_argument('--model-dir',type=Path,required=True)
p.add_argument('--prompts',type=Path,required=True)
p.add_argument('--template-attempt',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
seed_all(20261130)
model,_=load_qwen(a.model_dir)
inputs=read_json(a.prompts)['prompts'][:4]
prompts=[]
for i,(item,padding) in enumerate(zip(inputs,[0,2,4,8])):
    prompts.append(dict(item,request_id=f'fixture-{i}',input_ids=[151643]*padding+item['input_ids'],
                        attention_mask=[0]*padding+[1]*2048))
def sampler(logits,step,active):
    # Safe token 100 keeps unselected requests alive. Only termination events
    # are injected; Router and Expert computation always execute the real model.
    return torch.tensor([151643 if (row==0 and step==0) or (row==1 and step==2) else 100
                         for row in active],device=logits.device,dtype=torch.long)
options=DecodeOptions(output_tokens=4,terminal_probe=True,mode='natural_eos',prefill_chunk=256,eos_ids=(151643,151645))
collector=Collector(True,audit=True)
with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]), Adapter(model,collector) as adapter:
    data=run_decode(model,prompts,collector,options,sampler=sampler)
    require([s['active_batch_size'] for s in data['steps']]==[3,3,2,2], 'unexpected natural EOS compaction')
    require(data['prefill']['valid_lengths']==[2048]*4, 'padding counted as input')
    require(all(r['request_id']!='fixture-0' for r in data['raw']), 'EOS-ended request leaked into routes')
    m=read_json(a.template_attempt/'manifest.json')
    for key in ('rows','validation_scope','artifact_write_wall_ns','artifact_verify_wall_ns','artifact_hash_wall_ns','aggregation_validation_wall_ns','decode_and_capture_wall_ns','environment_file','environment_sha256'):
        m.pop(key,None)
    m.update(experiment_id='task04-eos-padding-diagnostic',batch_id='fixture-b004',repeat_id=0,mode='natural_eos',
             initial_batch_size=4,decode_options=asdict(options),input_prompt_ids=[x['prompt_id'] for x in inputs],
             workload_semantics='diagnostic_forced_eos_and_extra_masked_left_padding',
             forced_sampler=True,performance_measurement=False,started_utc=datetime.now(timezone.utc).isoformat(),
             repeat_policy='diagnostic_single_fixture',template_attempt=str(a.template_attempt),
             timings=data['timings'],memory_phases=data['memory_phases'],forward_types=data['forward_types'],
             final_kv_cache_bytes=data['final_kv_cache_bytes'],trace_buffer_bytes=collector.bytes,
             memory=None,command=sys.argv,run_hash=digest(dict(options=asdict(options),diagnostic='forced_eos_padding')),
             adapter_patch_sha256=digest(adapter.patch))
    write_batch(a.out,data,m,adapter.patch)
write_json(a.out/'diagnostic_result.json',dict(passed=True,active_batch_sizes=[3,3,2,2],effective_prompt_lengths=[2048]*4,
            tensor_prefill_width=2056,first_eos_positions=[r['first_eos_position'] for r in data['requests']],
            actual_checkpoint_dispatch=True,forced_eos_fixture=True,not_a_performance_or_natural_serving_sample=True))
print(json.dumps(validate_batch(a.out,require_checkpoint=True)))

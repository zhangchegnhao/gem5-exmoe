"""Freeze repeat-000 plan and compare every batch to the six existing manifests.
CPU-only: does not import torch or load a checkpoint.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from benchmarks.router_trace.common import sha256, write_json
from benchmarks.router_trace.inputs import load_config, load_prompts, plan_batches

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
root=Path.cwd(); task=root/'experiments/router_trace_task05';workload=root/'experiments/router_trace_workload_v1'
c=load_config(task/'config/repeat000.json');inputs=load_prompts(workload/'frozen/prompt_manifest.json',c)
assert c['seed']==20261130 and c['repeats']==3 and c['decode']==dict(output_tokens=128,terminal_probe=True,mode='fixed_active',prefill_chunk=256,eos_ids=[151643,151645])
assert len(inputs['prompts'])==256
batches=plan_batches(c,inputs);selected=[b for b in batches if b['repeat_id']==0]
assert len(selected)==380 and len({b['batch_id'] for b in selected})==380
counts=Counter(b['batch_size'] for b in selected)
assert counts=={1:256,4:64,8:32,16:16,32:8,64:4}
checks=[]
for size in c['batch_sizes']:
    file=workload/f'frozen/batches/bs-{size:03d}.json';m=json.loads(file.read_text())
    assert m['prompt_manifest_sha256']==sha256(workload/'frozen/prompt_manifest.json')
    planned=[b for b in batches if b['batch_size']==size]
    assert len(planned)==len(m['batches'])
    for expected,actual in zip(m['batches'],planned):
        assert all(expected[k]==v for k,v in actual.items())
        assert expected['prompt_ids']==[inputs['prompts'][i]['prompt_id'] for i in actual['prompt_indices']]
        assert expected['batch_uid']==f"repeat-{actual['repeat_id']:03d}/{actual['batch_id']}" and expected['decode_step_start']==1
    for repeat in range(3):
        indices=[i for b in planned if b['repeat_id']==repeat for i in b['prompt_indices']]
        assert sorted(indices)==list(range(256))
    checks.append(dict(batch_size=size,path=str(file.relative_to(root)),sha256=sha256(file),repeat000_batches=counts[size],all_three_repeat_groupings_exact=True))
assert not a.out.exists()
write_json(a.out,dict(passed=True,repeat_id=0,batch_count=380,config_sha256=sha256(task/'config/repeat000.json'),
    prompts_sha256=sha256(workload/'frozen/prompt_manifest.json'),batch_manifests=checks,batches=selected,
    output_root='/data/router-task05/results/repeat-000',
    frozen_protocol=dict(model='Qwen/Qwen1.5-MoE-A2.7B',revision='1a758c50ecb6350748b9ce0a99d2352fd9fc11c9',transformers='4.46.3',torch='2.5.1+cu121',precision='bfloat16',gpu='NVIDIA A100-SXM4-80GB',allocator='expandable_segments:True',attention='sdpa: FLASH_ATTENTION or EFFICIENT_ATTENTION; math prohibited',prefill_chunk=256,prompt_tokens=2048,output_tokens=128,seed=20261130),
    counts=dict(prefill_chunk_forwards=3040,normal_decode_forwards=48260,terminal_probes=380,routed_raw_with_probe=18874368,routed_aggregate_with_probe=70041600,shared_raw_with_probe=4718592,shared_aggregate_with_probe=1167360,routed_raw_normal_only=18726912,routed_aggregate_normal_only=69494400),
    repeat_interpretation='identical prompt order/grouping and greedy seed; repeats 1/2 require separate authorization and are deterministic replication, not independent samples',
    execution_authorized=False))
print(json.dumps(dict(passed=True,batches=380,counts=dict(counts),output=str(a.out))))

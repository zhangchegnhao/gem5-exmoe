"""Read Pilot measurements only; never executes a model or formal matrix."""
import argparse
import json
from pathlib import Path
import statistics

p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
read=lambda p:json.loads(p.read_text())
groups=[]
for b in [1,4,8,16,32,64]:
    run=a.root/f'capacity-bs-{b:03d}'
    row=dict(batch_size=b,status='not_completed')
    if (run/'COMPLETED.json').exists():
        done=read(run/'COMPLETED.json');assert done['batch_count']==1
        attempt=run/done['batches'][0];m=read(attempt/'manifest.json');t=m['timings']
        types=[r['forward_type'] for r in m['forward_types']]
        assert types.count('prefill')==8 and types.count('normal_decode')==127 and types.count('terminal_probe')==1
        assert m['rows']['raw']==b*128*24*4 and m['rows']['aggregate']==128*24*60
        assert m['final_kv_cache_bytes']==2*b*24*2176*16*128*2
        row.update(status='validated',attempt=str(attempt),memory=m['memory'],memory_phases=m['memory_phases'],
                   timings_ns=t,model_parameter_bytes=m['model_parameter_bytes'],kv_bytes=m['final_kv_cache_bytes'],
                   artifact_write_ns=m['artifact_write_wall_ns'],aggregation_validation_ns=m['aggregation_validation_wall_ns'],
                   artifact_verify_ns=m['artifact_verify_wall_ns'],artifact_hash_ns=m['artifact_hash_wall_ns'],final_matrix_validation_ns=done['final_validation_wall_ns'],
                   parquet_bytes=sum(p.stat().st_size for p in attempt.rglob('*.parquet')),
                   npz_bytes=(attempt/'stats/load_tensor.npz').stat().st_size,
                   all_batch_files_bytes=sum(p.stat().st_size for p in attempt.rglob('*') if p.is_file()),
                   pipeline_wall_ns=done['final_validation_wall_ns']+m['decode_and_capture_wall_ns']+sum(m[k] for k in ['artifact_write_wall_ns','aggregation_validation_wall_ns','artifact_verify_wall_ns','artifact_hash_wall_ns']),
                   timing_sample_count=1,oom=False,router_statistics_passed=True)
    elif (run/'failure.json').exists():
        row.update(status='failed',failure=read(run/'failure.json'))
    overhead=a.root/f'overhead-bs-{b:03d}'
    if (overhead/'COMPLETED.json').exists():
        done=read(overhead/'COMPLETED.json');r=read(overhead/done['batches'][0]/'overhead.json')
        row['overhead']=r
        row['median_normal_decode_overhead']=statistics.median(x['on']['timings']['normal_decode_and_sampling_wall_ns']/x['off']['timings']['normal_decode_and_sampling_wall_ns']-1 for x in r['records'])
    groups.append(row)
complete=all(g['status']=='validated' for g in groups)
result=dict(groups=groups,all_capacity_groups_complete=complete,timing_scope='synchronized phase wall time includes Python dispatch/sampling; NOT sum of pure CUDA kernel durations')
if complete:
    mapping={'prefill_hours':lambda g:g['timings_ns']['prefill_and_first_sample_wall_ns'],
             'normal_decode_hours':lambda g:g['timings_ns']['normal_decode_and_sampling_wall_ns'],
             'terminal_probe_hours':lambda g:g['timings_ns']['terminal_probe_wall_ns'],
             'trace_materialization_hours':lambda g:g['timings_ns']['trace_materialize_wall_ns'],
             'artifact_write_hours':lambda g:g['artifact_write_ns'],
             'aggregation_and_validation_hours':lambda g:g['aggregation_validation_ns']+g['artifact_verify_ns']+g['artifact_hash_ns']+g['final_matrix_validation_ns'],
             'pipeline_hours':lambda g:g['pipeline_wall_ns']}
    result['three_repeat_estimate']={k:sum(3*(256//g['batch_size'])*f(g)/3.6e12 for g in groups) for k,f in mapping.items()}
    result['three_repeat_estimate'].update(parquet_bytes=sum(3*(256//g['batch_size'])*g['parquet_bytes'] for g in groups),
        npz_bytes=sum(3*(256//g['batch_size'])*g['npz_bytes'] for g in groups),
        batch_artifact_bytes=sum(3*(256//g['batch_size'])*g['all_batch_files_bytes'] for g in groups),
        batch_count=1140,normal_forwards=144780,terminal_probes=1140,routed_raw_rows=56623104,routed_aggregate_rows=210124800,
        scope='one capacity timing sample per BS; add 3 loads/inspection, final validation, transfer and 20-30% contingency; not guaranteed rental hours')
a.out.write_text(json.dumps(result,indent=2)+'\n')

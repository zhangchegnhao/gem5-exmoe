"""Exact row arithmetic + synthetic codec measurements; NOT real Router traces."""
import io
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmarks.router_trace.artifacts import schema
from benchmarks.router_trace.common import write_json


def codec_fixture(b: int, scenario: str):
    s, l, e, k = 128, 24, 60, 4
    rng = np.random.default_rng(20261130+b)
    indices = (np.broadcast_to(np.arange(k), (s, l, b, k)) if scenario == "skewed" else
               np.argsort(rng.random((s, l, b, e)), axis=-1)[..., :k])
    loads = np.zeros((s, l, e), dtype=np.uint8)
    for t in range(s):
        for layer in range(l):
            loads[t, layer] = np.bincount(indices[t, layer].ravel(), minlength=e)
    assert np.all(loads.sum(axis=2, dtype=np.uint64) == b*k) and loads.max() <= b
    raw_n = s*l*b*k
    t = np.repeat(np.arange(1, s+1, dtype=np.uint32), l*b*k)
    token_ids = rng.integers(0, 151643, size=(s, b), dtype=np.uint32)
    raw = dict(experiment_id=["storage-fixture-not-real"]*raw_n, repeat_id=np.zeros(raw_n, dtype=np.uint16),
               mode=["fixed_active"]*raw_n, batch_id=[f"b{b:03d}-c000-g000"]*raw_n,
               decode_step=t, layer_id=np.tile(np.repeat(np.arange(l, dtype=np.uint16), b*k), s),
               request_id=np.tile(np.repeat([f"b{b:03d}-c000-g000-r{i:03d}" for i in range(b)], k), s*l),
               token_id=np.broadcast_to(token_ids[:, None, :, None], (s, l, b, k)).ravel(),
               token_position=2048+t-1, active_batch_size=np.full(raw_n, b, dtype=np.uint32),
               terminal_probe=t==128, after_eos=np.zeros(raw_n, dtype=np.bool_), forward_id=8+t,
               expert_kind=["routed"]*raw_n, expert_id=indices.ravel().astype(np.uint16),
               route_slot=np.tile(np.arange(k, dtype=np.uint8), s*l*b),
               routing_weight=rng.integers(1, 1000, raw_n).astype(np.float32)/8192)
    agg_n=s*l*e
    at=np.repeat(np.arange(1,s+1,dtype=np.uint32),l*e)
    al=np.tile(np.repeat(np.arange(l,dtype=np.uint16),e),s)
    agg=dict(experiment_id=["storage-fixture-not-real"]*agg_n,repeat_id=np.zeros(agg_n,dtype=np.uint16),
             mode=["fixed_active"]*agg_n,batch_id=[f"b{b:03d}-c000-g000"]*agg_n,
             decode_step=at,layer_id=al,moe_layer_index=al,expert_kind=["routed"]*agg_n,
             expert_id=np.tile(np.arange(e,dtype=np.uint16),s*l),token_load=loads.ravel().astype(np.uint32),
             active_batch_size=np.full(agg_n,b,dtype=np.uint32),terminal_probe=at==128)
    sizes={}
    for name,cols in [('raw',raw),('aggregate',agg)]:
        table=pa.Table.from_pydict(cols,schema=schema(name));sink=pa.BufferOutputStream()
        pq.write_table(table,sink,compression='zstd',row_group_size=65536)
        buf=sink.getvalue(); restored=pq.read_table(pa.BufferReader(buf))
        assert restored.equals(table)
        sizes[name+'_parquet_bytes_per_batch']=len(buf)
    bio=io.BytesIO()
    np.savez_compressed(bio,load=loads,decode_steps=np.arange(1,s+1,dtype=np.uint32),
                        layer_ids=np.arange(l,dtype=np.uint16),expert_ids=np.arange(e,dtype=np.uint16),
                        active_batch_sizes=np.full(s,b,dtype=np.uint32),terminal_probe=np.arange(s)==127,
                        experiment_id=np.asarray('storage-fixture-not-real'),repeat_id=np.asarray(0),
                        batch_id=np.asarray(f'b{b:03d}-c000-g000'),mode=np.asarray('fixed_active'),
                        schema_version=np.asarray('router-trace/1.0'))
    sizes['npz_bytes_per_batch']=len(bio.getvalue())
    with np.load(io.BytesIO(bio.getvalue())) as a: assert np.array_equal(a['load'],loads)
    return sizes


if __name__ == '__main__':
    groups=[]
    for b in (1,4,8,16,32,64):
        count=256//b
        row=dict(batch_size=b,batches_per_repeat=count,
                 normal_decode_forwards=count*127,terminal_probes=count,total_decode_forwards=count*128,
                 prefill_chunk_forwards=count*8,routed_raw_rows=256*128*24*4,
                 routed_aggregate_rows=count*128*24*60,shared_raw_rows=256*128*24,
                 shared_aggregate_rows=count*128*24,
                 uint8_load_bytes_per_repeat=count*128*24*60,
                 uint32_load_bytes_per_repeat=count*128*24*60*4)
        row['codec_scenarios']={name:codec_fixture(b,name) for name in ('skewed','dispersed')}
        groups.append(row)
        print(b,row['codec_scenarios'],flush=True)
    totals={k:sum(row[k] for row in groups) for k in groups[0] if k not in ('batch_size','codec_scenarios')}
    estimates={scenario:{kind:sum(row['batches_per_repeat']*row['codec_scenarios'][scenario][kind] for row in groups)
                         for kind in groups[0]['codec_scenarios'][scenario]}
               for scenario in ('skewed','dispersed')}
    report=dict(scope='Exact fixed-active counts; codec sizes measured from synthetic fixtures, NOT bounds or real-model observations',
                groups=groups,per_repeat=totals,three_repeats={k:v*3 for k,v in totals.items()},
                codec_bytes_per_repeat=estimates,
                parquet_inclusions='routed raw and dense aggregate only; shared/auxiliary/audit/provenance/backup not included',
                operational_disk_budget_gib=30,backup_additional_gib=30,
                uint8_safe_reason='unique experts per token => per-expert load <= active_B <=64; reduce with uint64 since B*K may be256')
    write_json(ROOT/'experiments/router_trace_workload_v1/reports/storage_estimate.json',report)

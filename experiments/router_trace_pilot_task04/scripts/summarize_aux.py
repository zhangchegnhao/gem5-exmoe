"""Summarize completed Pilot evidence, without running inference."""
import argparse,csv,json,datetime
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--variant',default='');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
assert not a.out.exists()
read=lambda f:json.loads(f.read_text())
log_prefix=f'{a.variant}-' if a.variant else ''
samples=[]
with (a.root/'logs/gpu-telemetry.csv').open() as f:
 for row in csv.DictReader(f):
  row={k.strip():v.strip() for k,v in row.items()}
  t=datetime.datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
  samples.append((t,float(row['memory.used [MiB]'].split()[0])))
rows=[]
for b in [1,4,8,16,32,64]:
 run=a.root/'results'/a.variant/f'capacity-bs-{b:03d}'
 if not (run/'COMPLETED.json').exists():continue
 attempt=run/read(run/'COMPLETED.json')['batches'][0];m=read(attempt/'manifest.json')
 start=datetime.datetime.fromisoformat(m['started_utc']).timestamp()
 end=start+m['decode_and_capture_wall_ns']/1e9
 values=[v for t,v in samples if start<=t<=end]
 eq=read(a.root/'results'/a.variant/f'short-bs-{b:03d}/pilot_equivalence.json')
 import pyarrow.parquet as pq
 requests=pq.ParquetFile(attempt/'traces/requests.parquet').read().to_pylist()
 tokens=pq.ParquetFile(attempt/'traces/tokens.parquet').read().to_pylist()
 rows.append(dict(batch_size=b,equivalence={k:eq[k] for k in ['passed','logits_max_abs_error','forwards','audited_raw_rows','compared_expert_input_tensors','compared_dispatch_outputs']},
  driver_sample_peak_mib=max(values) if values else None,driver_samples=len(values),
  driver_sampling_scope='200ms sampled lower bound during production batch window; CUDA allocator peaks in manifest are distinct',
  request_count=len(requests),eos_requests=sum(r['first_eos_position'] is not None for r in requests),
  after_eos_token_records=sum(r['after_eos'] for r in tokens),
  zero_load_rows=sum(r['token_load']==0 for r in pq.ParquetFile(attempt/'stats/expert_load.parquet').read().to_pylist()),
  checkpoint_load=read(run/'model-load-000.json'),
  process=read(a.root/f'logs/{log_prefix}capacity-bs-{b:03d}-process.json')))
a.out.write_text(json.dumps(dict(groups=rows,global_driver_sample_peak_mib=max(v for _,v in samples),samples=len(samples)),indent=2)+'\n')

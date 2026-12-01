"""Compare actual BS1 standard-128 and extra-probe artifacts, without inference."""
import argparse,json,hashlib
from pathlib import Path
import pyarrow.parquet as pq

p=argparse.ArgumentParser();p.add_argument('with_probe',type=Path);p.add_argument('standard',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
def attempt(run):
    done=json.loads((run/'COMPLETED.json').read_text());assert done['batch_count']==1
    return run/done['batches'][0]
x,y=attempt(a.with_probe),attempt(a.standard)
rx=pq.ParquetFile(x/'traces/requests.parquet').read().to_pylist();ry=pq.ParquetFile(y/'traces/requests.parquet').read().to_pylist()
assert [r['generated_token_ids'] for r in rx]==[r['generated_token_ids'] for r in ry]
assert all(r['generated_token_count']==128 for r in rx+ry)
ignore={'experiment_id','repeat_id','mode','batch_id'}
def rows(root):
    return [{k:v for k,v in r.items() if k not in ignore} for r in pq.ParquetFile(root/'traces/raw_routes/part-00000.parquet').read().to_pylist() if not r['terminal_probe']]
assert rows(x)==rows(y)
stepsx=pq.ParquetFile(x/'traces/steps.parquet').read().to_pylist();stepsy=pq.ParquetFile(y/'traces/steps.parquet').read().to_pylist()
assert len(stepsx)==128 and len(stepsy)==127 and sum(r['terminal_probe'] for r in stepsx)==1
assert all(not r['terminal_probe'] for r in stepsy)
tokens=pq.ParquetFile(x/'traces/tokens.parquet').read().to_pylist()
assert [r['output_token_id'] for r in tokens if r['terminal_probe']]==[None]
a.out.write_text(json.dumps(dict(passed=True,outputs=128,standard_normal_forwards=127,extra_probe_forwards=1,
                  normal_route_indices_and_execution_weights_exact=True,generated_tokens_exact=True,no_token_129=True),indent=2)+'\n')

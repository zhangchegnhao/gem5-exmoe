"""Summarize immutable final export, with explicit phase and wall-clock scopes."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('export_root', type=Path)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
assert not a.out.exists()
run = a.export_root / 'results/repeat-000'
commits = sorted(run.rglob('COMMITTED.json'))
attempts = list(run.rglob('attempt-*'))
assert len(commits) == len(attempts) == 380
assert not list(run.rglob('error.log')) and not list(run.rglob('failure.json'))
phase_counts = Counter()
groups = {}
for commit in commits:
    m = json.loads((commit.parent / 'manifest.json').read_text())
    b = m['initial_batch_size']
    assert m['repeat_id'] == 0 and m['mode'] == 'fixed_active'
    kinds = [x['forward_type'] for x in m['forward_types']]
    assert kinds == ['prefill'] * 8 + ['normal_decode'] * 127 + ['terminal_probe']
    assert [x['forward_id'] for x in m['forward_types']] == list(range(1, 137))
    phase_counts.update(kinds)
    groups.setdefault(b, []).append(m)
memory = []
for b, rows in sorted(groups.items()):
    memory.append(dict(
        batch_size=b, batches=len(rows),
        phases={phase: {
            key: max(m['memory_phases'][phase][key] for m in rows)
            for key in ('peak_allocated_bytes', 'peak_reserved_bytes', 'inactive_split_bytes')
        } for phase in ('prefill', 'normal_decode', 'terminal_probe')},
        minimum_driver_free_at_batch_end_bytes=min(m['memory']['driver_free_bytes_at_batch_end'] for m in rows),
        final_kv_cache_bytes=sorted({m['final_kv_cache_bytes'] for m in rows}),
        model_parameter_bytes=sorted({m['model_parameter_bytes'] for m in rows})))
logs = a.export_root / 'logs'
launch = json.loads(next(logs.glob('launch-*.json')).read_text())
exit_info = json.loads(next(logs.glob('exit-*.json')).read_text())
accepted = json.loads(next(logs.glob('accepted-cli-*.json')).read_text())
done = json.loads((run / 'COMPLETED.json').read_text())
assert exit_info['exit_code'] == 0 and accepted['passed']
dt = lambda s: datetime.fromisoformat(s)
telemetry = list(csv.DictReader(next(logs.glob('gpu-*.csv')).open()))
used = [int(x[' memory.used [MiB]'].split()[0]) for x in telemetry]
free = [int(x[' memory.free [MiB]'].split()[0]) for x in telemetry]
files = [x for x in run.rglob('*') if x.is_file()]
result = dict(
    passed=True, repeat_id=0, batches=380, failed_attempts=0, retries=0,
    forward_counts=dict(phase_counts), forward_metadata_exact=True,
    started_utc=launch['started_utc'], cli_finished_utc=exit_info['finished_utc'],
    cloud_accepted_utc=accepted['finished_utc'],
    cli_wall_seconds=exit_info['elapsed_seconds'],
    cli_final_validation_seconds=done['final_validation_wall_ns'] / 1e9,
    launch_through_collection_before_final_validation_seconds=(
        exit_info['elapsed_seconds'] - done['final_validation_wall_ns'] / 1e9),
    extra_cli_acceptance_seconds=(dt(accepted['finished_utc']) - dt(exit_info['finished_utc'])).total_seconds(),
    cloud_start_to_accepted_seconds=(dt(accepted['finished_utc']) - dt(launch['started_utc'])).total_seconds(),
    memory=memory,
    driver_telemetry=dict(samples=len(telemetry), interval_ms=1000,
        peak_used_mib=max(used), minimum_free_mib=min(free),
        scope='sampled driver peak; lower bound, separate from exact allocator peak'),
    run_files=len(files), run_bytes=sum(x.stat().st_size for x in files),
    parquet_files=sum(x.suffix == '.parquet' for x in files),
    npz_files=sum(x.suffix == '.npz' for x in files),
    next_repeats_started=False,
    timing_scope='phase wall clocks include Python and sampling; no pure kernel or energy estimate')
a.out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'memory'}, indent=2))

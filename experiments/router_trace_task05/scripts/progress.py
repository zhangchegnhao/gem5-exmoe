"""Lightweight progress from immutable COMMITTED metadata, no tensor reads."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
r=Path('/data/router-task05/results/repeat-000')
counts=Counter();seconds=Counter();peaks=[];latest=None
for p in r.glob('repeat-000/fixed_active/bs-*/*/attempt-*/COMMITTED.json'):
 m=json.loads((p.parent/'manifest.json').read_text());b=m['initial_batch_size'];counts[b]+=1
 seconds[b]+=m['decode_and_capture_wall_ns']/1e9+sum(m.get(k,0)/1e9 for k in ['artifact_write_wall_ns','aggregation_validation_wall_ns','artifact_verify_wall_ns','artifact_hash_wall_ns'])
 peaks.append(m['memory']['peak_reserved_bytes'])
 latest=max(latest or '',m['started_utc'])
logs=Path('/data/router-task05/logs');launches=sorted(logs.glob('launch-*.json'));launch=json.loads(launches[-1].read_text()) if launches else None
now=datetime.now(timezone.utc);elapsed=(now-datetime.fromisoformat(launch['started_utc'])).total_seconds() if launch else None
print(json.dumps(dict(at_utc=now.isoformat(),committed=sum(counts.values()),by_bs=dict(counts),batch_mean_seconds={b:seconds[b]/counts[b] for b in counts},elapsed_seconds=elapsed,peak_reserved_gib=max(peaks)/2**30 if peaks else None,last_batch_started_utc=latest,completed=(r/'COMPLETED.json').exists(),failure=json.loads((r/'failure.json').read_text()) if (r/'failure.json').exists() else None,cli_accepted=bool(list(logs.glob('accepted-cli-*.json'))))))

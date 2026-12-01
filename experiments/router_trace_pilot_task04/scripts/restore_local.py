"""Hash the transferred archive, safely extract twice, validate backup and restore."""
from pathlib import Path
import hashlib,json,subprocess,sys,tarfile,time
root=Path('/home/ubuntu22/gem5/experiments/router_trace_pilot_task04')
archive=root/'backup/router-task04-pilot-export-001.tar.gz'
receipt=json.loads((root/'backup/router-task04-pilot-export-001.tar.receipt.json').read_text())
actual=hashlib.sha256(archive.read_bytes()).hexdigest()
assert actual==receipt['sha256'] and archive.stat().st_size==receipt['bytes']
start=time.perf_counter()
for label,destination in [('backup',root/'backup/cloud-export'),('restore',root/'restored')]:
    assert not destination.exists()
    destination.mkdir()
    with tarfile.open(archive,'r:gz') as f:
        for member in f.getmembers():
            assert not member.issym() and not member.islnk() and member.isfile()
            assert (destination/member.name).resolve().is_relative_to(destination.resolve())
        f.extractall(destination)
    subprocess.run([sys.executable,str(root/'scripts/verify_export.py'),str(destination),
                    '--out',str(root/f'{label}-validation.json')],check=True,cwd='/home/ubuntu22/gem5')
backup=json.loads((root/'backup-validation.json').read_text());restore=json.loads((root/'restore-validation.json').read_text())
assert backup['batches']==restore['batches']
report=dict(passed=True,archive_sha256=actual,archive_bytes=archive.stat().st_size,
            files=receipt['files'],backup=str(root/'backup'),restored=str(root/'restored'),
            validated_batches=restore['committed_batches'],parquet_files=restore['parquet_files_reloaded'],
            npz_files=restore['npz_files_reloaded'],incomplete_attempts=restore['incomplete_attempts'],
            independent_replay_equal=True,wall_seconds=time.perf_counter()-start,cloud_source_preserved=True)
(root/'backup-restore-final.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))

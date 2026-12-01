"""Persistent local backup/restore rehearsal, including interrupted batch resume."""
import argparse
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.router_trace.common import ROOT, read_json, sha256, write_json
from benchmarks.router_trace.cli import run_matrix
from benchmarks.router_trace.server import backup_run
from benchmarks.router_trace.artifacts import validate_batch, replay_expert
import benchmarks.router_trace.decode as decode_module


def hashes(path):
    return {str(p.relative_to(path)): sha256(p) for p in path.rglob("*") if p.is_file()}


def restore(source, dest):
    before = hashes(source)
    shutil.copytree(source, dest)
    assert before == hashes(dest)
    reports = [validate_batch(c.parent) for c in dest.rglob("COMMITTED.json")]
    return dict(files=len(before), hashes_identical=True, validated_batches=len(reports))


def run(base):
    base.mkdir(parents=True, exist_ok=False)
    args = argparse.Namespace(config=ROOT/"configs/mock.json", prompts=ROOT/"configs/mock_prompts.json",
                              out=base/"interrupted", dry_run=False, resume=False, model_dir=None,
                              repeat_id=None, measure_overhead=False)
    original = decode_module.run_decode
    calls = 0
    def fail_second(*a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("intentional Task03 interruption after one committed batch")
        return original(*a, **kw)
    try:
        with patch.object(decode_module, "run_decode", side_effect=fail_second):
            run_matrix(args)
    except RuntimeError as exc:
        assert "intentional Task03" in str(exc)
    else:
        raise AssertionError("fault not injected")
    commits = list(args.out.rglob("COMMITTED.json"))
    assert len(commits) == 1
    committed_relative = commits[0].parent.relative_to(args.out)
    committed_hashes = hashes(commits[0].parent)
    failed = [p for p in args.out.rglob("manifest.json") if read_json(p)["status"] == "failed"]
    assert len(failed) == 1
    failed_relative = failed[0].relative_to(args.out)
    failed_hash = sha256(failed[0])
    partial_backup = backup_run(args.out, base/"partial-backup")
    partial_restore = restore(base/"partial-backup", base/"restored-partial")
    args.out = base/"restored-partial"
    args.resume = True
    run_matrix(args)
    assert read_json(args.out/"COMPLETED.json")["batch_count"] == 5
    assert sha256(args.out/failed_relative) == failed_hash
    assert hashes(args.out/committed_relative) == committed_hashes
    new_attempt = (args.out/failed_relative).parent.parent/"attempt-001/COMMITTED.json"
    assert new_attempt.exists()
    full_backup = backup_run(args.out, base/"complete-backup")
    full_restore = restore(base/"complete-backup", base/"restored-complete")
    restored = base/"restored-complete"
    # Complete matrix identity validation plus Parquet/NPZ validation and sequence replay.
    import subprocess
    subprocess.run([sys.executable, "-m", "benchmarks.router_trace.cli", "validate", str(restored)], check=True)
    first = next(restored.rglob("COMMITTED.json")).parent
    m = read_json(first/"manifest.json")
    sequence = replay_expert(first, m["inventory"][0]["layer_id"], 0)
    write_json(base/"expert_replay.json", sequence)
    report = dict(passed=True, backup_kind="local_independent_directories_only", remote_target="TODO: configure",
                  partial_backup=partial_backup, partial_restore=partial_restore,
                  completed_backup=full_backup, completed_restore=full_restore,
                  original_committed_batch_unchanged=True, failed_attempt_preserved=True,
                  incomplete_batch_restarted_at_prefill=True, resumed_new_attempt=str(new_attempt.relative_to(base)),
                  parquet_npz_reload_and_exact_validation=True, expert_sequence_replayed=True)
    write_json(base.parent/"reports/backup_restore.json", report)
    print(report)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)

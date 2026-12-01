"""Entry point: python -m benchmarks.router_trace.cli --help."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import logging
from pathlib import Path
import shutil
import sys
import time
import traceback

from .common import (ROOT, SCHEMA_VERSION, collect_environment, digest, read_json,
                     require, sha256, source_files, write_json)
from .inputs import load_config, load_prompts, plan_batches


def run_matrix(args):
    c = load_config(args.config)
    inputs = load_prompts(args.prompts, c)
    batches = plan_batches(c, inputs)
    repeat_id = getattr(args, "repeat_id", None)
    if repeat_id is not None:
        require(0 <= repeat_id < c["repeats"], "repeat-id outside configured repeats")
        batches = [b for b in batches if b["repeat_id"] == repeat_id]
    measure_overhead = getattr(args, "measure_overhead", False)
    require(not measure_overhead or c["purpose"] != "full", "overhead measurement is Pilot only")
    sources = {str(p.relative_to(ROOT.parent)): sha256(p) for p in source_files()}
    contract = dict(config=c, prompt_manifest_sha256=sha256(args.prompts), batches=batches,
                    source_sha256=sources, measure_overhead=measure_overhead,
                    repeat_execution="separate_process" if repeat_id is not None else "single_process_matrix")
    run_hash = digest(contract)
    if args.dry_run:
        require(not args.resume, "dry-run cannot resume")
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/"plan.json", dict(contract, run_hash=run_hash, status="planned_no_model_loaded"))
        print(json.dumps(dict(status="planned_no_model_loaded", batches=len(batches), output=str(args.out))))
        return
    if args.resume:
        require(args.out.is_dir(), "resume requires existing output")
        old = read_json(args.out/"plan.json")
        require(old["run_hash"] == run_hash, "resume config/input/source differs; use a new experiment output")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _execute(args, c, inputs, batches, sources, contract, run_hash)


def _execute(args, c, inputs, batches, sources, contract, run_hash):
    from .adapter import Adapter, inventory, UPSTREAM_SHA256
    from .artifacts import write_batch, validate_batch
    from .collector import Collector
    from .decode import DecodeOptions, run_decode
    from .models import load_qwen, mock_model, seed_all
    from .server import check_environment, inspect_snapshot
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend

    logger = logging.getLogger("router_trace")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(args.out/"run.log")
    logger.addHandler(handler)
    console = logging.StreamHandler(sys.stdout)
    logger.addHandler(console)
    batch_path = None
    manifest = None
    try:
        if not args.resume:
            write_json(args.out/"plan.json", dict(contract, run_hash=run_hash))
            shutil.copyfile(args.config, args.out/"config.json")
            shutil.copyfile(args.prompts, args.out/"prompt_manifest.json")
            for p in source_files():
                destination = args.out/"provenance"/p.relative_to(ROOT.parent)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, destination)
        # Validate completed batches before loading a model. Resume never appends to a partial batch.
        pending, completed = [], []
        for batch in batches:
            parent = args.out/f"repeat-{batch['repeat_id']:03d}"/c["decode"]["mode"]/f"bs-{batch['batch_size']:03d}"/batch["batch_id"]
            commits = sorted(parent.glob("attempt-*/COMMITTED.json"))
            require(len(commits) <= 1, "multiple committed attempts for one batch")
            if commits:
                validate_batch(commits[0].parent)
                m = read_json(commits[0].parent/"manifest.json")
                require(m["run_hash"] == run_hash, "committed batch contract mismatch")
                completed.append(str(commits[0].parent.relative_to(args.out)))
            else:
                pending.append((batch, parent))
        if pending:
            env = check_environment(require_cuda=c["backend"] == "qwen")
            env_root = args.out/"environments"
            env_root.mkdir(exist_ok=True)
            env_number = 0
            while (env_root/f"session-{env_number:03d}.json").exists():
                env_number += 1
            env_path = env_root/f"session-{env_number:03d}.json"
            write_json(env_path, env)
            require(env["passed"], "; ".join(env["errors"]))
            seed_all(c["seed"])
            loading_started = time.perf_counter_ns()
            inspection_ns = 0
            if c["backend"] == "mock":
                torch.set_num_threads(1)
                model = mock_model(c["mock_layers"], c["mock_experts"], c["mock_top_k"])
                model_provenance = dict(origin="synthetic_random_qwen", checkpoint_loaded=False)
            else:
                require(args.model_dir is not None, "--model-dir must be a local pinned snapshot; no automatic downloads")
                model_provenance = inspect_snapshot(args.model_dir)
                inspection_ns = time.perf_counter_ns()-loading_started
                require(inputs["tokenizer_files_sha256"] == model_provenance["tokenizer_files_sha256"],
                        "Prompt tokenizer file hashes differ from loaded snapshot")
                model, tokenizer = load_qwen(args.model_dir)
                del tokenizer
                model_provenance["origin"] = "qwen_checkpoint"
            write_json(args.out/f"model-load-{env_number:03d}.json",
                       dict(snapshot_inspection_wall_ns=inspection_ns,
                            load_wall_ns=time.perf_counter_ns()-loading_started-inspection_ns,
                            model_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                            cuda_allocated_bytes=torch.cuda.memory_allocated() if c["backend"] == "qwen" else None,
                            cuda_reserved_bytes=torch.cuda.memory_reserved() if c["backend"] == "qwen" else None))
            # JSON normalizes config maps such as id2label from integer to string keys.
            model_snapshot = json.loads(json.dumps(dict(provenance=model_provenance,
                                        inventory=inventory(model), config=model.config.to_dict())))
            if (args.out/"model_inventory.json").exists():
                require(read_json(args.out/"model_inventory.json") == model_snapshot,
                        "resume model/snapshot provenance changed")
            else:
                write_json(args.out/"model_inventory.json", model_snapshot)
            if c["backend"] == "qwen" and c["purpose"] == "smoke":
                from .pilot import verify_equivalence
                first = batches[0]
                probe_prompts = [dict(inputs["prompts"][i], request_id=f"pilot-{j}")
                                 for j, i in enumerate(first["prompt_indices"])]
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    equivalence = verify_equivalence(model, probe_prompts, DecodeOptions(**c["decode"]), output_dir=args.out)
                equivalence.update(model_origin="qwen_checkpoint", model_provenance=model_provenance,
                                   source_sha256=sources)
                write_json(args.out/"pilot_equivalence.json", equivalence)
        for batch, parent in pending:
            batch_path = None
            manifest = None
            parent.mkdir(parents=True, exist_ok=True)
            number = 0
            while (parent/f"attempt-{number:03d}").exists():
                number += 1
            batch_path = parent/f"attempt-{number:03d}"
            batch_path.mkdir()
            (batch_path/"logs").mkdir()
            prompts = [dict(inputs["prompts"][i], request_id=f"{batch['batch_id']}-r{j:03d}")
                       for j, i in enumerate(batch["prompt_indices"])]
            options = DecodeOptions(**c["decode"])
            manifest = dict(schema_version=SCHEMA_VERSION, experiment_id=c["experiment_id"],
                            repeat_id=batch["repeat_id"], mode=options.mode, batch_id=batch["batch_id"],
                            initial_batch_size=len(prompts), run_hash=run_hash, status="running",
                            route_origin="actual_dispatch", model_origin=model_provenance["origin"],
                            model_provenance=model_provenance, inventory=inventory(model),
                            model_config=model.config.to_dict(), vocab_size=model.config.vocab_size,
                            upstream_sha256=UPSTREAM_SHA256, source_sha256=sources,
                            input_prompt_ids=[p["prompt_id"] for p in prompts],
                            trace_enabled=c["trace_enabled"], audit=c["audit"], decode_options=asdict(options),
                            load_tensor_dtype="uint8", repeat_policy="same_prompt_order_deterministic_replay",
                            repeat_execution=contract["repeat_execution"],
                            workload_semantics=("controlled_fixed_batch_ignore_eos" if options.mode == "fixed_active"
                                                else "natural_eos_no_replenishment"),
                            eos_continuation_markers=["first_eos_position", "after_eos"],
                            dtype=str(next(model.parameters()).dtype), weight_stage="post_cast_execution",
                            weight_storage_dtype="float32", shared_weight_recorded=False,
                            seed=c["seed"], dataset_id=c["dataset_id"],
                            prompt_manifest_sha256=contract["prompt_manifest_sha256"],
                            environment_file=str(env_path.relative_to(args.out)),
                            environment_sha256=sha256(env_path),
                            command=list(sys.argv), cwd=str(Path.cwd()),
                            started_utc=datetime.now(timezone.utc).isoformat())
            write_json(batch_path/"manifest.json", manifest)
            logger.info("Start repeat=%s %s -> %s", batch["repeat_id"], batch["batch_id"], batch_path)
            start = time.perf_counter_ns()
            if getattr(args, "measure_overhead", False):
                from .pilot import measure_overhead
                context = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]) if c["backend"] == "qwen" else nullcontext()
                with context:
                    overhead = measure_overhead(model, prompts, options)
                write_json(batch_path/"overhead.json", overhead)
                start = time.perf_counter_ns()
            collector = Collector(c["trace_enabled"], c["audit"], c["max_buffer_bytes"])
            if c["backend"] == "qwen":
                torch.cuda.reset_peak_memory_stats()
            attention_context = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]) if c["backend"] == "qwen" else nullcontext()
            with Adapter(model, collector) as adapter, attention_context:
                data = run_decode(model, prompts, collector, options)
                manifest["adapter_patch_sha256"] = digest(adapter.patch)
                manifest["decode_and_capture_wall_ns"] = time.perf_counter_ns()-start
                manifest["trace_buffer_bytes"] = collector.bytes
                manifest["timings"] = data["timings"]
                manifest["forward_types"] = data["forward_types"]
                manifest["replay_default"] = "normal_decode_only; explicitly opt in to terminal_probe for route observation"
                manifest["memory_phases"] = data["memory_phases"]
                manifest["final_kv_cache_bytes"] = data["final_kv_cache_bytes"]
                manifest["model_parameter_bytes"] = sum(p.numel()*p.element_size() for p in model.parameters())
                if c["backend"] == "qwen":
                    torch.cuda.synchronize()
                    free, total = torch.cuda.mem_get_info()
                    manifest["memory"] = dict(peak_allocated_bytes=max([torch.cuda.max_memory_allocated()]+[v["peak_allocated_bytes"] for v in data["memory_phases"].values()]),
                                              peak_reserved_bytes=max([torch.cuda.max_memory_reserved()]+[v["peak_reserved_bytes"] for v in data["memory_phases"].values()]),
                                              driver_free_bytes_at_batch_end=free, total_bytes=total)
                    require(manifest["memory"]["peak_reserved_bytes"] <= total*0.9 and free >= total*0.1,
                            "less than 10% GPU memory margin; batch not accepted")
                else:
                    manifest["memory"] = None
                write_batch(batch_path, data, manifest, adapter.patch)
            completed.append(str(batch_path.relative_to(args.out)))
            logger.info("Validated %s: %s raw rows, %s steps", batch["batch_id"], len(data["raw"]), len(data["steps"]))
            # Release all device trace buffers before the next batch.
            del data, collector
            batch_path = None
        require(len(completed) == len(batches), "matrix incomplete")
        final_validation_started = time.perf_counter_ns()
        for relative in completed:
            validate_batch(args.out/relative)
        write_json(args.out/"COMPLETED.json", dict(run_hash=run_hash, batch_count=len(batches),
                                                   batches=completed, status="validated",
                                                   final_validation_wall_ns=time.perf_counter_ns()-final_validation_started))
        logger.info("Complete: %s validated batches", len(completed))
    except BaseException as exc:
        error = traceback.format_exc()
        (args.out/"error.log").write_text(error)
        write_json(args.out/"failure.json", dict(failure_type=type(exc).__name__, error=str(exc),
                   oom=isinstance(exc, torch.cuda.OutOfMemoryError),
                   batch_path=str(batch_path) if batch_path else None))
        if batch_path is not None and not (batch_path/"COMMITTED.json").exists():
            manifest = dict(manifest or {}, status="failed", error=str(exc),
                            oom=isinstance(exc, torch.cuda.OutOfMemoryError),
                            failure_type=type(exc).__name__)
            if c["backend"] == "qwen" and torch.cuda.is_available():
                manifest["failure_memory"] = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write_json(batch_path/"manifest.json", manifest)
            (batch_path/"logs/error.log").write_text(error)
        logger.error("Failed; committed batches retained: %s", exc)
        raise
    finally:
        logger.removeHandler(handler)
        logger.removeHandler(console)
        handler.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="explicitly run CPU mock or local Qwen snapshot")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--prompts", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model-dir", type=Path)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--repeat-id", type=int, help="run exactly this configured repeat in an independent process")
    run.add_argument("--measure-overhead", action="store_true", help="Pilot only: warm-up + 3 paired trace-off/on runs per batch")
    env = sub.add_parser("check-env")
    env.add_argument("--require-cuda", action="store_true")
    env.add_argument("--out", type=Path, required=True)
    model = sub.add_parser("check-model")
    model.add_argument("--model-dir", type=Path, required=True)
    model.add_argument("--load", action="store_true", help="load BF16 weights onto A100 after environment checks")
    model.add_argument("--tokenizer-only", action="store_true")
    model.add_argument("--out", type=Path, required=True)
    val = sub.add_parser("validate")
    val.add_argument("path", type=Path)
    val.add_argument("--require-checkpoint", action="store_true")
    replay = sub.add_parser("replay")
    replay.add_argument("path", type=Path)
    replay.add_argument("--layer", type=int, required=True)
    replay.add_argument("--expert", type=int, required=True)
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--include-terminal-probe", action="store_true", help="opt in to extra route-only observation")
    backup = sub.add_parser("backup")
    backup.add_argument("source", type=Path)
    backup.add_argument("destination", type=Path)
    return p


def main():
    args = parser().parse_args()
    if args.command == "run":
        run_matrix(args)
        return
    if hasattr(args, "out"):
        require(not args.out.exists(), "output already exists")
        args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "check-env":
        from .server import check_environment
        result = check_environment(args.require_cuda)
        write_json(args.out, result)
        require(result["passed"], "; ".join(result["errors"]))
    elif args.command == "check-model":
        from .server import inspect_snapshot, check_environment
        result = inspect_snapshot(args.model_dir, not args.tokenizer_only)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        result["tokenizer_check"] = dict(size=len(tok), sample_ids=tok.encode("Router trace check", add_special_tokens=False))
        if args.load:
            require(not args.tokenizer_only, "--load conflicts with --tokenizer-only")
            env = check_environment(True)
            require(env["passed"], str(env["errors"]))
            from .models import load_qwen
            from .adapter import inventory
            model, _ = load_qwen(args.model_dir)
            result["loaded_inventory"] = inventory(model)
        write_json(args.out, result)
    elif args.command == "validate":
        from .artifacts import validate_batch
        paths = [args.path] if (args.path/"COMMITTED.json").exists() else [p.parent for p in sorted(args.path.rglob("COMMITTED.json"))]
        require(paths, "no committed batches")
        for path in paths:
            validate_batch(path, require_checkpoint=args.require_checkpoint)
        if (args.path/"plan.json").exists():
            plan = read_json(args.path/"plan.json")
            require((args.path/"COMPLETED.json").exists(), "matrix is partial; validate an individual attempt instead")
            done = read_json(args.path/"COMPLETED.json")
            require(done["run_hash"] == plan["run_hash"] and len(paths) == len(plan["batches"]) == done["batch_count"], "matrix coverage mismatch")
            actual = {(read_json(path/"manifest.json")["repeat_id"], read_json(path/"manifest.json")["batch_id"]) for path in paths}
            require(actual == {(b["repeat_id"], b["batch_id"]) for b in plan["batches"]}, "matrix batch identity mismatch")
            require(set(done["batches"]) == {str(path.relative_to(args.path)) for path in paths}, "completion paths mismatch")
        print(json.dumps(dict(passed=True, batches=len(paths))))
    elif args.command == "replay":
        from .artifacts import replay_expert
        write_json(args.out, replay_expert(args.path, args.layer, args.expert, include_terminal_probe=args.include_terminal_probe))
    elif args.command == "backup":
        from .server import backup_run
        print(json.dumps(backup_run(args.source, args.destination)))


if __name__ == "__main__":
    main()

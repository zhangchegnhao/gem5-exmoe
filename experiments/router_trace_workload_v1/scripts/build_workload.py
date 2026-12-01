"""Rebuild frozen workload offline from pinned Parquet and tokenizer files.

Run from repository root with .venvs/router-trace/bin/python. --out must be new.
No network access or model loading; source download URLs/hashes accompany output.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from benchmarks.router_trace.common import MODEL_ID, REVISION, digest, sha256, write_json
from benchmarks.router_trace.prepare_prompts import prepare
from benchmarks.router_trace.inputs import load_config, load_prompts, plan_batches
from benchmarks.router_trace.server import inspect_snapshot


def build(source_root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    sources = source_root/"sources"
    records, source_info = [], []
    specs = [
        ("encyclopedia", "wikitext_api.json", "wikitext", "CC-BY-SA-3.0 / GFDL; card prose also states CC-BY-SA-4.0", ["wikitext-2-raw-v1/train-00000-of-00001.parquet"]),
        ("news", "izumi-lab_wikinews-en-20230728_api.json", "wikinews", "CC-BY-2.5", ["data/train-00000-of-00001-0a340a98021bbf76.parquet"]),
        ("math", "gsm8k_api.json", "gsm8k", "MIT", ["main/train-00000-of-00001.parquet"]),
        ("code", "mbpp_api.json", "mbpp", "CC-BY-4.0", [f"full/{s}-00000-of-00001.parquet" for s in ("train", "test", "validation", "prompt")]),
    ]
    for domain, metadata, folder, license_name, files in specs:
        info = json.loads((sources/metadata).read_text())
        count_before = len(records)
        artifacts = []
        for relative in files:
            path = sources/folder/relative
            rows = pq.ParquetFile(path).read().to_pylist()
            artifacts.append(dict(path=str(path.relative_to(source_root)), sha256=sha256(path),
                                  url=f"https://huggingface.co/datasets/{info['id']}/resolve/{info['sha']}/{relative}", rows=len(rows)))
            if domain == "encyclopedia":
                # Reassemble WikiText paragraph rows into articles before sampling.
                articles, current, start = [], [], 0
                for i, row in enumerate(rows):
                    text = row["text"]
                    if re.match(r"^\s*= [^=].* =\s*$", text) and current:
                        articles.append((start, i, "".join(current)))
                        current, start = [], i
                    current.append(text)
                if current:
                    articles.append((start, len(rows), "".join(current)))
                for first, end, text in articles:
                    if not text.strip():
                        continue
                    title = next((line.strip().strip("= ") for line in text.splitlines() if line.strip()), "unknown")
                    records.append(dict(id=f"{relative}:rows-{first}-{end-1}", text=text, source=domain,
                                        source_revision=info["sha"], license=license_name,
                                        attribution=dict(repository=info["id"], file=relative, row_start=first, row_end_exclusive=end,
                                                         title=title, source_url="https://en.wikipedia.org/wiki/"+title.replace(" ", "_"))))
                continue
            for i, row in enumerate(rows):
                if domain == "news":
                    text = row["title"]+"\n\n"+row["text"]
                    original_id = row["url"]
                elif domain == "math":
                    text = "Question:\n"+row["question"]+"\nAnswer:\n"+row["answer"]
                    original_id = f"{relative}:row-{i}"
                else:
                    text = ("Task:\n"+row["text"]+"\nSolution:\n"+row["code"]+
                            "\nTest setup:\n"+row["test_setup_code"]+
                            "\nTests:\n"+"\n".join(row["test_list"])+
                            "\nChallenge tests:\n"+"\n".join(row["challenge_test_list"]))
                    original_id = f"task_id={row['task_id']}"
                records.append(dict(id=original_id, text=text, source=domain, source_revision=info["sha"],
                                    license=license_name, attribution=dict(repository=info["id"], file=relative,
                                                                          row=i, original_id=original_id)))
        source_info.append(dict(domain=domain, repository=info["id"], revision=info["sha"],
                                license=license_name, candidate_documents=len(records)-count_before,
                                files=artifacts, proportion=0.25, prompt_count=64))
    tok_provenance = inspect_snapshot(source_root/"tokenizer", include_weights=False)
    tok = AutoTokenizer.from_pretrained(source_root/"tokenizer", local_files_only=True, trust_remote_code=False)
    prompts = prepare(records, tok, seed=20261130, length=2048, per_source=64, cohort_size=64)
    lookup = {(r["source"], r["id"]): r for r in records}
    selected = set()
    for prompt in prompts:
        prompt["token_length"] = len(prompt["input_ids"])
        prompt["special_token_count"] = sum(t in tok.all_special_ids for t in prompt["input_ids"])
        for span in prompt["provenance"]:
            key = (prompt["source"], span["record_id"])
            selected.add(key)
            span["attribution"] = lookup[key]["attribution"]
    with (out/"selected_documents.jsonl").open("x") as f:
        for key in sorted(selected):
            f.write(json.dumps(lookup[key], ensure_ascii=False)+"\n")
    config = dict(dataset_id="mixed-open-v1", schema_version="router-workload/1.0", seed=20261130,
                  proportions_confirmed_by_user=True, source_info=source_info,
                  prompt_count=256, prompt_tokens=2048, tokenizer_model=MODEL_ID, tokenizer_revision=REVISION,
                  tokenizer_files_sha256=tok_provenance["tokenizer_files_sha256"],
                  add_special_tokens=False, chat_template=False, automatic_bos_eos=False,
                  separator="\n\n", separator_ids=tok.encode("\n\n", add_special_tokens=False),
                  truncation="nonoverlapping 2048-token stream slices; unused source tail discarded",
                  padding="none; mask all ones", corpus_order="source then stable record ID; Python Random(20261130) shuffle",
                  code_fields="text + code + test_setup_code + test_list + challenge_test_list; all four official splits",
                  repeat_policy="3 independent processes, identical prompt order/grouping/greedy seed; not new independent samples")
    write_json(out/"dataset_config.json", config)
    manifest = dict(schema_version="router-prompts/1.0", dataset_id=config["dataset_id"], synthetic=False,
                    tokenizer_model=MODEL_ID, tokenizer_revision=REVISION,
                    tokenizer_files_sha256=config["tokenizer_files_sha256"], seed=20261130,
                    dataset_config_sha256=sha256(out/"dataset_config.json"),
                    selected_documents_sha256=sha256(out/"selected_documents.jsonl"),
                    special_tokens_policy="no special tokens inserted; checked no special IDs in resulting prompts",
                    prompts=prompts)
    write_json(out/"prompt_manifest.json", manifest)
    (out/"config").mkdir()
    for name in ("qwen_smoke", "qwen_capacity_pilot", "qwen_bs64_stress", "qwen_full"):
        c = json.loads((ROOT/f"benchmarks/router_trace/configs/{name}.json").read_text())
        c.update(dataset_id=config["dataset_id"], experiment_id=c["experiment_id"].replace("-v1", "-mixed-open-v1"))
        if name == "qwen_full":
            c["repeats"] = 3
        write_json(out/f"config/{name}.json", c)
    full = load_config(out/"config/qwen_full.json")
    load_prompts(out/"prompt_manifest.json", full)
    batches = plan_batches(full, manifest)
    (out/"batches").mkdir()
    for b in full["batch_sizes"]:
        groups = [dict(x, prompt_ids=[prompts[i]["prompt_id"] for i in x["prompt_indices"]],
                       batch_uid=f"repeat-{x['repeat_id']:03d}/{x['batch_id']}", decode_step_start=1)
                  for x in batches if x["batch_size"] == b]
        write_json(out/f"batches/bs-{b:03d}.json", dict(schema_version="router-batches/1.0",
                   prompt_manifest_sha256=sha256(out/"prompt_manifest.json"), batch_size=b, repeats=3,
                   repeat_policy=config["repeat_policy"], batches=groups))
    # Independently reconstruct every span from its original document token IDs.
    token_cache = {}
    for key in selected:
        text = lookup[key]["text"].replace("\r\n", "\n").replace("\r", "\n")
        token_cache[key] = tok.encode(text, add_special_tokens=False)
    for p in prompts:
        restored = []
        for s in p["provenance"]:
            ids = config["separator_ids"] if s["separator"] else token_cache[p["source"], s["record_id"]]
            begin, n = s["document_token_start"], s["prompt_end"]-s["prompt_start"]
            assert s["prompt_start"] == len(restored)
            restored.extend(ids[begin:begin+n])
        assert restored == p["input_ids"] and len(restored) == 2048
        assert p["special_token_count"] == 0 and p["attention_mask"] == [1]*2048
        assert digest({k:p[k] for k in ("input_ids", "attention_mask")}) == p["token_sha256"]
    pool = {p["prompt_id"] for p in prompts}
    assert len(pool) == len({p["token_sha256"] for p in prompts}) == 256
    for b in full["batch_sizes"]:
        for rep in range(3):
            ids = [prompts[i]["prompt_id"] for x in batches if x["batch_size"] == b and x["repeat_id"] == rep for i in x["prompt_indices"]]
            assert len(ids) == 256 and set(ids) == pool
    report = dict(passed=True, prompt_count=256, min_input_length=2048, max_input_length=2048,
                  effective_tokens=256*2048, padding_tokens=0, special_token_ids_count=0,
                  unique_token_hashes=256, source_counts=dict(Counter(p["source"] for p in prompts)),
                  selected_document_counts=dict(Counter(k[0] for k in selected)),
                  spans_reconstructed_exactly=True, batch_count_per_repeat=380, repeats=3,
                  total_batches=len(batches), all_batch_sizes_same_pool=True,
                  tokenizer_vocab_size=len(tok), tokenizer_special_ids=tok.all_special_ids)
    write_json(out/"integrity_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    build(a.source_root, a.out)

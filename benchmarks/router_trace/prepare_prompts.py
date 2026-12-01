"""Build exact-length Mixed prompts from local JSONL; never downloads any weights.

Each JSONL record: id, text, source, source_revision, license.
All sources are packed separately; cross-document spans and separators are saved.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from .common import MODEL_ID, REVISION, digest, require, sha256, write_json


def prepare(records: list[dict], tokenizer, *, seed=20261130, length=2048,
            per_source=64, cohort_size=64) -> list[dict]:
    groups = defaultdict(list)
    seen = set()
    for r in records:
        require(all(r.get(k) for k in ("id", "text", "source", "source_revision", "license")), "corpus provenance missing")
        key = (r["source"], r["id"])
        require(key not in seen, "duplicate source record")
        seen.add(key)
        groups[r["source"]].append(r)
    require(len(groups) == 4 and length > 0 and per_source > 0 and cohort_size > 0
            and cohort_size % 4 == 0 and per_source % (cohort_size//4) == 0,
            "Mixed v1 requires four sources and balanced complete cohorts")
    rng = random.Random(seed)
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    by_source = {}
    for source in sorted(groups):
        documents = sorted(groups[source], key=lambda r: r["id"])
        rng.shuffle(documents)
        stream, spans = [], []
        for doc in documents:
            text = doc["text"].replace("\r\n", "\n").replace("\r", "\n")
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            begin = len(stream)
            stream.extend(ids)
            spans.append(dict(start=begin, end=len(stream), record_id=doc["id"],
                              source_revision=doc["source_revision"], license=doc["license"],
                              text_sha256=digest(text), separator=False))
            begin = len(stream)
            stream.extend(separator)
            spans.append(dict(start=begin, end=len(stream), record_id=doc["id"],
                              source_revision=doc["source_revision"], license=doc["license"],
                              text_sha256=digest(text), separator=True))
            if len(stream) >= length*per_source:
                break
        require(len(stream) >= length*per_source, f"insufficient effective tokens for {source}; no padding")
        chunks = []
        for j in range(per_source):
            begin, end = j*length, (j+1)*length
            ids = stream[begin:end]
            provenance = [dict(span, prompt_start=max(begin, span["start"])-begin,
                               prompt_end=min(end, span["end"])-begin,
                               document_token_start=max(begin, span["start"])-span["start"])
                          for span in spans if span["start"] < end and span["end"] > begin]
            payload = dict(input_ids=ids, attention_mask=[1]*length)
            checksum = digest(payload)
            chunks.append(dict(prompt_id=f"{digest(source)[:12]}-{j:04d}-{checksum[:12]}", source=source,
                               provenance=provenance, token_sha256=checksum, **payload))
        by_source[source] = chunks
    prompts = []
    portion = cohort_size//4
    for i in range(per_source//portion):
        cohort = [p for s in sorted(by_source) for p in by_source[s][i*portion:(i+1)*portion]]
        rng.shuffle(cohort)
        for p in cohort:
            p["cohort_id"] = f"c{i:03d}"
        prompts.extend(cohort)
    return prompts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--dataset-id", default="mixed-v1")
    p.add_argument("--per-source", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), "output already exists")
    from .server import inspect_snapshot
    from transformers import AutoTokenizer
    provenance = inspect_snapshot(args.tokenizer_dir, include_weights=False)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True, trust_remote_code=False)
    records = [json.loads(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    prompts = prepare(records, tokenizer, seed=args.seed, per_source=args.per_source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(schema_version="router-prompts/1.0", dataset_id=args.dataset_id,
                             synthetic=False, tokenizer_model=MODEL_ID, tokenizer_revision=REVISION,
                             tokenizer_files_sha256=provenance["tokenizer_files_sha256"],
                             corpus_sha256=sha256(args.corpus), seed=args.seed, prompts=prompts))
    print(f"Prepared {len(prompts)} prompts, each 2048 effective tokens")


if __name__ == "__main__":
    main()

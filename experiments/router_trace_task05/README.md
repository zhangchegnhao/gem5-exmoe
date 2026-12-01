# Task05 repeat-000 — accepted

380/380 real Qwen batches passed, with no failed attempts or retries. Only repeat-000 was run; repeats 001/002 require separate authorization.

- [Final report](../../docs/experiments/router_trace_task05_repeat000_report.md)
- [Restore validation](checks/final-restore.json): 6,159 hashes, 3,040 Parquet files, 380 NPZ files, 380 full semantic checks.
- [Statistics](analysis-repeat000/summary.json): normal decode only, terminal probe excluded.
- [Figures](analysis-repeat000/figures/): six independent batch heatmaps and example expert series, distributions, activation/zero-load summary.
- [Independent sequences](analysis-repeat000/expert-layer0-expert0-by-batch.csv): each batch has its own 127-step series. Prompt identities are in `analysis-repeat000/batch-fingerprints.json`.

Raw archive: `backup/router-task05-final-001.tar.gz`.

SHA256: `7fb4c06093f5e8e2210d82bce5dbd19a9ce21e8f8a0b2e4d2c6ea3942ad0b242`.

Independent restored data: `restored/final-001/results/repeat-000/`. Cloud source remains `/data/router-task05/results/repeat-000`.

The separate `backup/task05-delivery-supplement-001.tar.gz` holds the final report, local checks, analysis, figures and scripts. Its receipt contains its archive hash; `delivery-sha256.json` inside it verifies each member. `SHA256SUMS.json` covers local delivery files, excluding backup/restored trees and the explicitly labeled Pilot analysis-script smoke output. The original raw archive has its own full export hash manifest.

Do not combine batches into a continuous time series. The workload is fixed-active, with `after_eos` continuations. Output sequences can differ across batch sizes despite identical prompt inputs; read the report before interpreting cross-BS differences. Repeats with identical grouping and greedy seed are deterministic-reproduction checks, not independent statistical samples.

No instance shutdown, deletion or cleanup was performed. Previous partial backups and original Pilot evidence remain preserved.

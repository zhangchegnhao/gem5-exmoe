# 2026-12-01 阶段 Git 快照

目的：保存当前已完成的采集工具、数据输入、实验分析和硬件文献核查。
基准提交 `580be57ba65b8d0541719782500762a2ef49ae97`，分支 `main`。

## 本次纳管

- `benchmarks/a100/`：真实 GPU 算子测量程序、配置、测试和指南；本目录尚无 A100 算子实测结果。
- `benchmarks/router_trace/`：Qwen Router Trace 采集、校验、回放、恢复工具及测试。
- `docs/experiments/`：实验规划、租赁需求、执行手册和 Pilot / repeat-000 报告。
- `experiments/router_trace_workload_v1/`：冻结 Mixed 输入、六组 batch 划分、可重建的小型语料源、
  Tokenizer、固定 revision/hash、归属与许可记录；保留原 SHA256 清单不改写。
- `experiments/router_trace_local_20261130/`：本地软件验证和小型原始样例。
- `experiments/router_trace_pilot_task04/`：真实 A100 Pilot 配置、工具、测量摘要、环境记录与验收结果。
- `experiments/router_trace_task05/`：repeat-000（380 batches）配置、统计、图表、恢复验收和原始归档 hash；
  不据此声称 repeats 001/002 已执行。
- `experiments/qwen_moe_hardware_spec_20261201/`：模型形状/存储/精度的提取脚本、测试、真实分片头部及报告；
  `results/final-v3/` 为现有正式版本。
- `docs/SIEVE_HARDWARE_REVIEW_20261201.md`：Sieve 原文硬件依据、参数、缺失项与复现边界。

## 本地保留、不上传的内容

Task04/Task05 的大型 `backup/` 和 `restored/`、重复恢复演练、Pilot 重复部署包、
Qwen 抽样矩阵二进制以及原本已忽略的未完成完整权重下载均保持原位。
`provenance/stage_snapshot_20261201.json` 记录 21 个主要归档/载荷的 SHA256 与 8 个目录的文件数/字节数。
编译产物、虚拟环境、A100 工具原有 runs/dist 排除规则延续。

**Git 快照不是完整原始数据备份。** 新 clone 可以获取工具、输入及分析证据，但若要重新逐请求
验证真实 Router Trace，需要另外恢复原云端导出归档；若重跑 Qwen 抽样权重 probe，需要按固定
模型 revision 重新获取 Range 载荷。原始报告中的本地路径不因此自动成为 Git 跟踪文件。

## 本次实际校验

```bash
PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python -m unittest discover -s benchmarks/a100/tests -v
HF_HOME=/tmp/router-trace-hf PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python -m unittest discover -s benchmarks/router_trace/tests -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s experiments/qwen_moe_hardware_spec_20261201/tests -v
PYTHONDONTWRITEBYTECODE=1 python3 experiments/router_trace_workload_v1/scripts/verify_bundle.py
PYTHONDONTWRITEBYTECODE=1 python3 experiments/qwen_moe_hardware_spec_20261201/scripts/validate_results.py experiments/qwen_moe_hardware_spec_20261201/results/final-v3
```

- A100 工具 10 项测试通过（CPU 数值检查，不是 GPU 性能测试）。
- Router Trace 工具 33 项测试通过（本地 CPU 功能/语义/恢复测试）。
- Qwen 规格提取 9 项测试通过。
- 冻结输入清单 50 个文件 SHA256 一致。
- Qwen final-v3 结果独立验收 PASS，报告哈希一致；仍未验证完整权重分片 SHA256。
- 另用 Python hashlib 逐项核对 Task05 `SHA256SUMS.json` 的 99 个交付文件，全部一致。
- 代码、配置管理与文档的暂存差异空白检查通过。完整证据树的检查提示原始 CSV 的 CRLF、
  Safetensors 头部填充及少量上游/日志空白；保留这些字节以维持原始 hash，未格式化数据或第三方文件。

本次不启动新的 GPU 实验、不变更运行协议、不修改 gem5/AttAcc/Ramulator 硬件实现，
不重新运行未变化的完整硬件验收矩阵。

# Router Trace Task 02：CPU本地闭环

这是一项**synthetic random Qwen2MoE**验证，不是官方Qwen checkpoint或A100实测。代码位于 `benchmarks/router_trace/`，详细运行说明/限制见其README与VALIDATION。

## 复现

从仓库根执行，输出目录须全新：

```bash
HF_HOME=/tmp/router-trace-hf PYTHONDONTWRITEBYTECODE=1 \
  .venvs/router-trace/bin/python -m unittest discover -s benchmarks/router_trace/tests -v

HF_HOME=/tmp/router-trace-hf .venvs/router-trace/bin/python -m benchmarks.router_trace.cli run \
  --config benchmarks/router_trace/configs/mock.json \
  --prompts benchmarks/router_trace/configs/mock_prompts.json \
  --out experiments/router_trace_local_20261130/runs/mock-v1

.venvs/router-trace/bin/python -m benchmarks.router_trace.cli validate \
  experiments/router_trace_local_20261130/runs/mock-v1
```

默认示例为3层、8 Routed Expert、Top4、每层1 Shared Expert。4个输入在BS1组成4个独立batch，在BS4组成1个batch；各6次Decode forward，含一次终点probe，输出Token仍为6个。示例累计576条routed raw、144条shared raw、720条routed aggregate（包含零负载）、90条shared aggregate。

BS4的完整示例目录：

```text
runs/mock-v1/repeat-000/fixed_active/bs-004/b004-c000-g000/attempt-000/
  traces/raw_routes/part-00000.parquet
  traces/raw_shared/part-00000.parquet
  traces/steps.parquet
  traces/tokens.parquet
  traces/requests.parquet
  stats/expert_load.parquet
  stats/shared_load.parquet
  stats/load_tensor.npz
  validation/raw_step1.csv
  validation/aggregate_step1.csv
  validation/dispatch_witness.parquet
  validation/report.json
  COMMITTED.json
```

`expert-l0-e0.json`由独立回放入口从已验证NPZ恢复，包含连续step、batch/repeat身份、active_B及terminal标记。`logs/tests-final.log`保留最终单测输出，`logs/cuda-preflight.json`保存本地CUDA不可用的明确拒绝结果。失败开发日志只用于诊断，不参与示例统计。

所有run含配置、输入清单、代码快照、环境快照、实际adapter.patch和hash。备份演练目录/分发包解包目录位于/tmp，不混作真实模型实验。没有Qwen权重或GPU性能数字。

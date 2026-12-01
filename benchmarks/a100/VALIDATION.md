# 本地验收：2026-11-25

## 结论

采集工具的配置、数值计算、计时记账和结果文件接口通过本地检查。
**没有采集任何 A100/CUDA 性能数据，CUDA Event 的真实设备执行、Flash Attention、
显存预算与 Nsight 命令仍需在目标 A100 上验证。**

## 环境

- 工作区基准提交：`580be57ba65b8d0541719782500762a2ef49ae97`；新增工具尚未提交。
- Python 3.10.12。
- 系统 Python 无 torch；`nvidia-smi` 返回无法连接 NVIDIA 驱动。
- 数值验证在独立 `/tmp/tokenstack-a100-check-20261125` 虚拟环境中使用
  `torch==2.5.1+cpu`，未修改 AttAcc 虚拟环境或系统 Python。
- 未安装 NumPy，PyTorch 有相应初始化 warning；这些脚本不使用 NumPy，数值测试正常通过。

## 实际执行及结果

从 `/home/ubuntu22/gem5` 执行：

```bash
PYTHONDONTWRITEBYTECODE=1 /tmp/tokenstack-a100-check-20261125/bin/python -m unittest discover -s benchmarks/a100/tests -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s benchmarks/a100/tests -v
```

- CPU torch 环境：**10 项测试全部通过**；其中数值测试覆盖 12 个 smoke case × FP16/BF16 两种精度。
- 无 torch 环境：8 项通过、2 项数值测试明确 skip。
- 验证输入维度/字段检查、可重复 case ID、逻辑字节/FLOPs、合成路由 slot 守恒、
  统计量、毫秒到微秒换算和批次调用数量。
- 计时记账单元测试采用明确标注的假 Event，仅验证换算逻辑，不作为测量结果。
- 导出测试使用临时目录中的虚构时间数据；验证 CPU/失败/缺失 case/重复 case/损坏时间或配置被拒绝，
  不把单元测试 fixture 保存为实验数据。
- 覆盖已有目录拒绝写入，比较拒绝前后文件字节保持一致。

```bash
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/a100/run.py --config benchmarks/a100/configs/moe_decode_example.json --mode plan --out benchmarks/a100/runs/local-plan-20261125-v1
PYTHONDONTWRITEBYTECODE=1 /tmp/tokenstack-a100-check-20261125/bin/python benchmarks/a100/run.py --config benchmarks/a100/configs/smoke.json --mode cpu-check --out benchmarks/a100/runs/local-cpu-smoke-20261125-v1
PYTHONDONTWRITEBYTECODE=1 /tmp/tokenstack-a100-check-20261125/bin/python benchmarks/a100/run.py --config benchmarks/a100/configs/smoke.json --mode cuda --out benchmarks/a100/runs/local-no-cuda-20261125-v1
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/a100/export_results.py benchmarks/a100/runs/local-cpu-smoke-20261125-v1
```

- Plan 成功展开 **39 个 case**，无计时数据。
- CPU smoke：**12/12 数值校验通过**，状态 `correctness_passed`，没有 `timing` 字段。
- CUDA 模式预检按预期退出 1，保存 `failed` manifest 与 `error.log`，未生成性能表。
- 将 CPU smoke 导出为 GPU 性能表被按预期拒绝（退出 1）。
- 上述原始运行目录保存在 `runs/`，Git 和分发包默认不包含它们；每个目录有当次源码快照。

## 修改边界

新增 `benchmarks/a100/`，根 README 仅新增工具入口。
未更改 GPU 模拟器参数、Ramulator2、TokenStack 硬件模型、gem5 源码、历史结果或现有依赖环境。
无需运行未改动的整个硬件验收矩阵。

## 目标机器的最后验收

按 README 的 CUDA smoke 命令运行，确认真实设备名称、12 个 case 数值检查和 CUDA Event 时间均有效，
然后执行 39 点示例并导出；正式研究前替换成目标模型尺寸、确认算子实现与研究对象一致。
此步骤完成前不得声称已经完成实卡校准或完整 MoE 基线。

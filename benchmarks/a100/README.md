# A100 算子采集工具包

准备日期：2026-11-25。为 TokenStack/MoE 研究采集真实 GPU 上的算子时间，
并保存可复查的配置、原始样本和环境信息。独立于 AttAcc、Ramulator2 与 gem5；
复制本目录即可使用，不需要整个仿真工程。

**当前提供的是可运行的采集程序，不是已完成的 A100 校准结果。**
本地检查环境没有可用 NVIDIA 驱动，CPU 数值检查不能证明 CUDA/Flash 后端已通过。
测试记录见 [VALIDATION.md](VALIDATION.md)。

## 1. 到 A100 机器上如何开始

需要 Linux、Python 3.10+、可正常工作的 NVIDIA 驱动和 CUDA 版 PyTorch。
推荐独占一块完整 A100，避免同卡其他工作；若使用 MIG，务必作为独立配置报告，
不能将其当作整卡 A100。记录 A100 40/80 GB、PCIe/SXM、实际频率/功耗限制。
本程序不会修改功耗、时钟、MIG 或终止其他进程。

在复制后的 `a100/` 目录执行：

```bash
nvidia-smi
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available())'
```

CUDA 12.1 wheel 需要兼容的驱动；驱动不兼容时应由机器管理员处理或选择经确认的 PyTorch CUDA 发行版。
wheel 自带运行时；这里不要求安装或重建系统 CUDA Toolkit。若已有适用环境，可直接用其 Python，
无需更改它。`torch==2.5.1` 是本工具的固定 API 目标，其他 >=2.5 版本虽可运行，但应分别记录结果。

先运行 **GPU smoke**（默认逻辑设备 0；若设置 CUDA_VISIBLE_DEVICES，编号随之改变）：

```bash
.venv/bin/python run.py --config configs/smoke.json --mode cuda --out runs/a100-smoke-001
.venv/bin/python export_results.py runs/a100-smoke-001
```

检查 `manifest.json` 为 `status: completed`，12 条 `cases.jsonl` 均有
`validation.passed: true`，每条都有真实 CUDA 样本。后端不可用、数值不符、OOM
或设备不是 A100 时返回非零退出码，保留已有证据；不会静默切换到 CPU 或其他 CUDA Attention 后端。

再测正式示例：

```bash
.venv/bin/python run.py --config configs/moe_decode_example.json --mode cuda --out runs/a100-moe-001
.venv/bin/python export_results.py runs/a100-moe-001
```

每次必须用**全新输出目录**，重复实验用 `-002`、`-003`，不覆盖原数据。
在热状态稳定后做多次独立运行，比较波动；采集前后环境快照不是连续温度/时钟监测。
多设备机器可加 `--device 1`；非 A100 对照实验必须明确加 `--allow-non-a100`，输出仍记录实际 GPU。

运行单个 suite 或 case：

```bash
.venv/bin/python run.py --config configs/moe_decode_example.json --mode cuda --case expert --out runs/a100-expert-001
```

`--case` 匹配 suite 名或 `plan.json` 的 case ID，支持 glob。选择少量 case 后，
只有所选 case 全部完成才可导出；不会把一个失败的完整任务伪装成成功的子集。

## 2. 测量范围和配置

| suite | 实际实现 | 范围 |
| --- | --- | --- |
| qkv / output_projection | PyTorch matmul | 无 bias，无 RoPE |
| decode_attention | 强制 Flash 或 Math 的 PyTorch SDPA，支持 GQA | 最新单 query 访问所有已给出的连续 KV；无 KV append、分页和 RoPE |
| router | matmul → FP32 softmax → top-k → 权重归一化 | 随机输入、随机权重，真实执行算子；不是模型路由轨迹 |
| expert | 三次 matmul + SiLU + 逐元素乘法（SwiGLU） | 单 Expert，无 grouped GEMM，无融合内核 |
| dispatch | 按 expert_id 稳定排序 + gather | 单 GPU Token 重排，无网络通信 |
| combine | 加权 FP32 index_add + dtype 转换 | 单 GPU 归并，无网络通信；原子归约顺序可能变化 |

`moe_decode_example.json` 使用 **合成** H=4096、I=14336、32 Q heads、8 KV heads、
head_dim=128、8 Experts、top-2 的尺寸，**没有加载模型、模型权重或 tokenizer**。
39 个测量点覆盖不同 Token 数、Expert Token 数，以及 batch=1/4、context=128/2048/8192。
这些参数不是从用户选定模型自动读取的，正式研究应先复制配置并改成目标模型/并行切分后的尺寸。

配置约定：

- `schema_version=1`；`dtype` 为 `float16`（W16A16）或 `bfloat16`，不可混用结果。
- `gemm`: m 是本次参与矩阵乘法的 Token 数；k/n 是输入/输出维度。
- `expert.tokens`: **该 Expert** 收到的 Token 数，不是全局 batch，也不是所有 Experts 总 Token 数。
- `attention.context`: 实际可见 KV 长度；输入形状为 Q `[B,Hq,1,D]`、K/V `[B,Hkv,S,D]`。
  最新 query 应看到完整已给定 KV，因此 `is_causal=False`；直接使用非方形 causal 掩码会改变语义。
- `balanced`: 各 Token 的 top-k slot 循环分配；`skewed`: 所有 Token 都选择同一组 top-k Experts。
  每 Token 内 Expert 不重复，slot 总数为 tokens×top_k；它们是负载压力用例，不是实际模型路由分布。
- `measurement.warmup/samples/inner_iterations`: 预热次数、样本数、每样本连续调用次数。
- `max_memory_fraction`: 保守的逐 case 内存估计预算相对于当前空闲显存的比例；包括 FP32 校验余量。
  这不是物理显存流量模型，不保证所有后端工作空间都能预估；实际 OOM 仍会明确失败。
- 未识别字段、重复 suite、无效维度会拒绝，避免拼写错误静默生效。

与当前模拟器相同，首选 FP16 输入/权重；为 FP32 校验关闭 TF32，并关闭 GEMM 的低精度中间归约选项。
该设置可能与实际推理框架默认行为不同，应以记录的运行设置解释结果。
脚本使用 PyTorch eager，不启用 torch.compile/CUDA Graph，不代表 vLLM/TensorRT-LLM 的优化内核性能。

## 3. 计时和字节数口径

每个 case 先构造输入、执行 FP32 参考检查、再预热并计时。输入创建、H2D、参考计算和预热不计入 ROI；
算子内部的输出/临时张量分配在 ROI 内（使用 PyTorch 缓存分配器）。验证检查浮点误差和整数输出精确一致，
Router 的接近并列值若导致 top-k 变化会明确失败，需要检查误差原因，而不是忽略失败。

每个样本：CUDA Event start → 连续 N 次操作 → Event end → 同步。
保存 CUDA Event 和 CPU wall-clock 的**总微秒数**及除以 N 后的平均微秒数。
Event 时间可能包括 CPU 提交不及时导致的流空隙；wall 时间还包含 Event 提交、最终同步。
两者都不能直接称为“纯计算时间”或“单独 CUDA launch 开销”。

**P05/P50/P95 是批次平均耗时样本的分布，不是单次调用尾延迟。**
默认示例 N=10；若关注逐次调用，复制配置设 `inner_iterations=1` 并增加样本数，另做一组实验。
所有重复调用重用输入，允许缓存变热；特别是小 GEMM 的权重可能驻留 L2，结果不能当作冷 HBM streaming 延迟。
正式模型的 working-set、cache/Graph/融合行为需要单独的整体执行验证。

- `matmul_flops` 按 FMA=2 FLOPs，仅计矩阵运算；Expert 不含 SiLU 等，Attention 不含 softmax。
- `matmul_equivalent_tflops = matmul_flops / median_us / 10^6`，不是 GPU 峰值或完整算子指令计数。
- `logical_io_bytes` 是输入和输出张量逻辑大小各计一次，**不是真实 HBM 流量**。
  不包含中间张量、重读、cache hit/miss、访存合并等。
- 不报告假造的 HBM 利用率、功耗积分、指令 Trace、TPOT 或端到端 MoE 提速。

## 4. 结果文件及回传

```text
runs/a100-moe-001/
  manifest.json                 状态、设备、软件、命令、源码哈希、配置哈希
  config.json                   实际配置
  plan.json                     所选 case、形状、seed、FLOPs/字节口径
  environment_before.json       驱动、GPU/进程/功耗/时钟/MIG 信息、pip freeze、Git 状态
  environment_after.json        结束时环境信息
  sources/                      运行时采集工具源码快照
  cases.jsonl                   每 case 的校验、合成路由、全部原始时间样本
  error.log                     仅失败时产生
  derived/summary.csv           人工查看性能表
  derived/latency_table.json     结构化整算子延迟表
```

`export_results.py` 只接受完整且所有 case 通过验证的 CUDA 结果，并核对样本数量、
微秒/平均值关系、汇总一致性与配置哈希；计划、CPU 检查和失败任务都不能导出成性能表。
这是内部一致性校验，不是硬件实测来源的密码学证明。

请回传**整个 run 目录**，不要只回传 CSV：

```bash
tar -czf a100-moe-001.tar.gz -C runs a100-moe-001
```

无需提供模型权重。本工具产生的是随机输入的微基准数据；环境快照会包含设备标识、
软件安装信息和 GPU 上的进程信息，分享时可按所在实验室的数据规定处理。

`latency_table.json` **尚未接入模拟器**。完整 Kernel 时间已包含 A100 的访存效果，
不能把它直接加到 Ramulator2 的 DRAM 时间上。后续需区分“整算子查表”与
“GPU 计算 + 新内存系统”的拆分模型，并用保留的实测 case/真实模型执行验证误差。
不能按峰值 FLOPs 比例直接外推到 B200。

## 5. 无 GPU 的准备与测试

计划生成只需要 Python 标准库：

```bash
python3 run.py --config configs/moe_decode_example.json --mode plan --out runs/plan-001
python3 -m unittest discover -s tests -v
```

没有 torch 时数值测试会明确 skip。安装 CPU 版 torch 后可以执行：

```bash
python3 run.py --config configs/smoke.json --mode cpu-check --out runs/cpu-check-001
```

CPU 检查强制 Math Attention，**不产生时间样本**，不验证 CUDA/Flash 的性能和可用性。
不要将大型尺寸配置用于 CPU 检查。

## 6. 可选 Nsight 诊断

在确认目标机器已安装 Nsight 后，使用**独立运行目录**做诊断，避免污染常规采集数据：

```bash
nsys profile --trace=cuda,nvtx --output=nsys-expert-001 .venv/bin/python run.py --config configs/smoke.json --mode cuda --case expert --nvtx --out runs/nsys-expert-001
```

`measure/<case_id>` NVTX 范围标识预热与计时阶段；环境采集及数值检查在范围外。
Nsight Compute 可进一步分析选定 Kernel 的 HBM 流量，但计数器名称和 replay 开销与工具版本相关，
本工具不自动推断计数器，也不会用 profiler 运行替代无 profiler 的正式时延测量。

完整 MoE 路由/KV 生命周期 Trace、跨 GPU NVLink、优化版 grouped GEMM 与实际框架整体 Decode
是后续采集任务，未包含在这一版中。

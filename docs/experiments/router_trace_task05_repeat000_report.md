# Task05 repeat-000：正式 Router Trace 采集与数据验收报告

2026-12-01（北京时间）。**首轮验收 PASS：380/380 个真实 Batch 全部完成；云端两次全量重读、本地独立恢复校验和分析通过，失败/重试均为0。** 仅执行repeat-000，未启动repeat-001/002。云端源数据保留，未关闭或销毁实例。

## 1. 目标、授权与启动门禁

目标是取得可以逐Batch回放的真实MoE Decode Expert Load数据集。用户在确认预算足够、磁盘扩容后明确回复“授权启动”；授权范围是repeat-000的380 Batch及验收、分析、备份。入口始终固定 `--repeat-id 0`，即使配置中保留repeats=3也没有执行其余两轮。用户未披露单价/累计费用，不能据SSH推算金额；采用其预算确认并设置6小时进程时限，不代表供应商自动停止计费。

正式启动前重新检查全部通过：独占单A100、allocator、高效SDPA、模型8个分片及Tokenizer SHA256、工作负载全Hash、六份Batch Manifest、39个锁定包、pip check及33个核心源文件。启动时结果盘可用75,389,669,376 B（70.21 GiB），超过30 GiB门禁；本地独立备份空间约307 GiB，Task04备份Hash复核通过。前期23 GiB磁盘不足和自身CUDA PID误判均在启动前解决，原日志保留，没有删除数据或降低门槛。

实际现场证据位于最终恢复树 `checks/launch-20261130T132942Z/`；授权位于 `logs/authorization-20261130T132942Z.json`。预检JSON的“NOT granted”仅表示预检工具本身不授予权限，正式启动使用单独的人类授权记录。

## 2. 实际冻结配置

- 模型Qwen/Qwen1.5-MoE-A2.7B；revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`。
- NVIDIA A100-SXM4-80GB，GPU UUID `GPU-d2b7254d-bbc0-9af8-b2d0-84c6471afdcf`；MIG关闭，单可见GPU。
- Driver580.159.04；Python3.10.12；torch2.5.1+cu121 / CUDA Runtime12.1；Transformers4.46.3；BF16。
- `CUDA_VISIBLE_DEVICES=0`；`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- SDPA只允许FLASH_ATTENTION/EFFICIENT_ATTENTION，禁止math回退；Prefill chunk256，末Token logits。
- 输入：四域各25%的冻结Mixed256 Prompt，每条2048有效Token；六档BS使用相同Prompt池和冻结分组。
- 输出128，greedy，seed20261130；固定活跃Batch，不因EOS停止；原始记录保留after_eos。
- 24层、60个Routed Expert、Top4；Shared单独保存。正式采集audit=false，Collector正确性继承Task04同源码真实ON/OFF与独立Dispatch验证，本轮没有重新做逐Batch参考实现对照。

Run hash：`7c1d3fd26f76d54214004fb4d7a457fb66db68be47fb4cd992459ac985ae6df0`。

[配置](../../experiments/router_trace_task05/config/repeat000.json) · [冻结分组逐条对照](../../experiments/router_trace_task05/checks/frozen-batch-plan.json) · [启动命令/时间](../../experiments/router_trace_task05/checks/actual-launch.json)

## 3. 完成数量、耗时和显存

实际CLI启动：2026-11-30 21:30:27北京时间。采集及每Batch提交约用 **3小时47分21秒**（含模型检查/加载及提交开销）；CLI随后全量重读18分43.9秒，于12月1日01:36:32以exit0结束，CLI总计 **4小时6分5.2秒**。启动器额外独立CLI验收19分15.8秒，于 **01:55:48** 通过；从启动到云端最终验收合计 **4小时25分20.9秒**。本地恢复语义校验另用358.22秒，分析171.88秒，两者有时间重叠，不应直接累加为端到端耗时。

下表为每Batch平均秒数。正常Decode含127次forward及采样；Probe另列。流水为decode/capture、聚合校验、写盘、重读和Hash之和，不含模型加载及两次全轮复验。阶段计时为CUDA边界同步的墙钟，包含Python和采样，不是纯GPU kernel时间。

| BS | 完成Batch | Prefill+首采样(s) | 正常Decode(s) | Probe(s) | 写盘(s) | Batch流水(s) | allocated / reserved峰值(GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256/256 | 2.606 | 25.651 | 0.203 | 0.710 | 32.289 | 27.083 / 27.213 |
| 4 | 64/64 | 2.652 | 28.977 | 0.229 | 0.811 | 36.689 | 28.303 / 28.658 |
| 8 | 32/32 | 2.854 | 32.379 | 0.256 | 0.940 | 41.562 | 29.931 / 30.514 |
| 16 | 16/16 | 3.240 | 37.442 | 0.297 | 1.220 | 49.628 | 33.185 / 34.420 |
| 32 | 8/8 | 4.192 | 44.215 | 0.348 | 1.725 | 62.410 | 39.695 / 41.588 |
| 64 | 4/4 | 6.519 | 52.650 | 0.418 | 2.787 | 83.949 | 52.716 / 56.959 |

全轮Prefill及首采样1039.645秒，正常Decode10620.596秒，Probe83.988秒，Trace物化35.714秒，writer308.253秒。物化中的批量转存/转换/list为16.277秒，CPU行构造19.366秒；这些是嵌套计时，不能重复累加，不能将前者称为纯PCIe传输时间。本轮未跑Collector OFF配对，因此不把这些计时或与Pilot的速度差异称为本轮精确采集增量开销。

模型参数28,631,568,384 B（26.665 GiB）。下表为各阶段实际allocated峰值；最终KV含Probe后长度2176，不能与正常生成结束的KV长度混用。

| BS | Prefill allocated(GiB) | 正常Decode allocated(GiB) | Probe allocated(GiB) | 最终KV(GiB) |
|---:|---:|---:|---:|---:|
| 1 | 27.063 | 27.083 | 27.083 | 0.398 |
| 4 | 28.233 | 28.303 | 28.303 | 1.594 |
| 8 | 29.793 | 29.929 | 29.931 | 3.188 |
| 16 | 32.913 | 33.182 | 33.185 | 6.375 |
| 32 | 39.153 | 39.689 | 39.695 | 12.750 |
| 64 | 51.632 | 52.704 | 52.716 | 25.500 |

全轮reserved峰值56.959 GiB，allocated峰值52.716 GiB。1秒间隔driver采样14,757点，最大used58,845 MiB（57.466 GiB），最小free22,307 MiB（21.784 GiB）；采样峰值是下界，与allocator精确峰值分开记录。全部Batch通过≥10%显存余量门禁，无OOM。记录的inactive_split_bytes均为0，不能据此声称已完成所有碎片归因。云端结束快照显示无compute进程、显存占用0；单次utilization字段仍返回24%，未据此作新的算力/功耗结论。

[最终时间/显存/Forward指标](../../experiments/router_trace_task05/checks/final-metrics.json) · [后运行云端快照](../../experiments/router_trace_task05/checks/cloud-postrun.txt)

## 4. 全部正确性与边界验收

以下检查覆盖全部380 Batch，均通过：

- 计划身份、repeat_id、batch_id、Prompt ID逐条一致；数量256/64/32/16/8/4，无缺失、重复或额外repeat；380个attempt全部为attempt-000。
- 每Token每层4个互异Routed Expert；24个物理层及MoE index一一映射；每层每步load总和为active_B×4。
- 全部60个Expert含零负载；原始路由、聚合表、Shared独立记录、NPZ逐项一致；Shared不作为第61个Routed Expert。
- NPZ为uint8、每Batch形状128×24×60，load≤BS≤64，所有累加使用宽整数；Layer/Expert/step轴和身份保持一致。
- 共3040次Prefill chunk、48260次normal_decode、380次terminal_probe，逐Batch严格为8+127+1；所有Manifest forward_type顺序和forward_id正确。
- Prefill采样第一个输出Token，正常Decode生成剩余127个；Probe只消费y128，不采样y129。每请求恰好128个输出，active_batch_size始终等于该Batch初始BS。
- 实际输入每条2048有效Token，无Padding进入正式路由；Prefill没有混入Decode Trace。EOS后继续生成显式标记after_eos。
- 3040个Parquet、380个NPZ全部可重读；云端提交前、云端两次全量检查和本地独立恢复检查通过，文件Hash一致。
- 默认分析/CLI replay排除Probe；已导出380条独立序列，每条127点，共48260点。不同Batch不拼接时间轴。

Python `replay_expert` 历史默认仍为包含Probe，直接调用时必须显式 `include_terminal_probe=False`；CLI默认和本轮分析均排除。没有能耗测量，Probe不属于正常生成延迟、能耗或在线工作负载。

[最终恢复验收](../../experiments/router_trace_task05/checks/final-restore.json) · [回放边界检查](../../experiments/router_trace_task05/checks/replay-boundaries.json)

## 5. 数据规模、保存与恢复

实际行数：Routed raw **18,874,368**；完整零负载aggregate **70,041,600**；Shared raw **4,718,592**；Shared aggregate **1,167,360**。含Probe共48,640个Batch-step；仅正常Decode时Routed raw为18,726,912，aggregate为69,494,400。1536个请求实例共生成196,608个输出Token。

全部Parquet65,573,871 B，NPZ9,544,375 B；Batch内全部产物156,571,775 B；run目录含来源/配置等共172,379,081 B。writer总时长308.253秒，Parquet+NPZ字节/整个writer时间约0.244 MB/s，仅表示含Python表构造和压缩的流水有效率，不代表磁盘峰值带宽。

已确认持久化位置在云实例之外的本地工程：

- 归档：`/home/ubuntu22/gem5/experiments/router_trace_task05/backup/router-task05-final-001.tar.gz`
- 独立恢复：`/home/ubuntu22/gem5/experiments/router_trace_task05/restored/final-001/`
- 云端原件：`/data/router-task05/results/repeat-000`，未删除。

最终归档73,014,207 B，6,160个归档成员（其中1个是完整Hash清单）。归档SHA256：

`7fb4c06093f5e8e2210d82bce5dbd19a9ce21e8f8a0b2e4d2c6ea3942ad0b242`

回传后归档Hash与大小一致；独立解包后6,159个文件Hash、380个Batch身份及全语义验证全部通过。阶段备份partial-001/002/003分别覆盖27/128/257 Batch，均保留并明确partial，不能替代最终归档。最终归档含运行配置、输入/源代码快照、模型Hash、环境/依赖、授权、日志、两次验收及Trace；完整模型权重不回传，官方revision和Hash可重建。

正式数据安全门禁已通过。没有自动关机、销毁或清理；供应商实例/持久盘计费仍由用户管理。本地报告、图表及新增分析脚本另随交付补充包保存，避免修改已验证的原始归档。

## 6. 初步负载统计

均值单位为每个 `(batch, normal_decode_step, layer)` 的激活专家数；零负载比例分母为对应BS的 `batch_count×127×24×60`，包含全部零值。EOS输入比例只统计正常Decode输入；输出比例统计首次EOS之后生成的输出Token，不含首次EOS本身，两者分母不同。

| BS | 平均激活Expert数 | 零负载比例 | after_eos正常输入 | 首次EOS后输出 | 出现EOS的请求 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.0000 | 93.333% | 2045/32512 (6.290%) | 2093/32768 (6.387%) | 48/256 |
| 4 | 14.4102 | 75.983% | 2142/32512 (6.588%) | 2192/32768 (6.689%) | 50/256 |
| 8 | 25.2196 | 57.967% | 1965/32512 (6.044%) | 2011/32768 (6.137%) | 46/256 |
| 16 | 39.6113 | 33.981% | 1921/32512 (5.909%) | 1971/32768 (6.015%) | 50/256 |
| 32 | 52.7168 | 12.139% | 1910/32512 (5.875%) | 1958/32768 (5.975%) | 48/256 |
| 64 | 58.9623 | 1.730% | 2021/32512 (6.216%) | 2070/32768 (6.317%) | 49/256 |

全轮正常输入中after_eos为12,004/195,072（6.154%），生成输出中首次EOS后Token为12,295/196,608（6.254%）。固定活跃Batch是受控负载，不等同于自然EOS在线Serving。Expert整数负载分布0…BS保存在summary.json，六档均通过直方图计数与负载总量守恒交叉检查。

[完整统计和逐层/负载分布](../../experiments/router_trace_task05/analysis-repeat000/summary.json) · [激活与零负载图](../../experiments/router_trace_task05/analysis-repeat000/figures/active-and-zero-load.png) · [负载分布图](../../experiments/router_trace_task05/analysis-repeat000/figures/load-distributions.png)

六档热力图位于 `analysis-repeat000/figures/heatmap-bs{001,004,008,016,032,064}-layer0.png`（另有PDF），每档仅选其首个独立Batch的物理Layer0，60×127，标题保留Batch身份。固定Layer0/Expert0的序列在 `expert-layer0-expert0-by-batch.csv`，Batch到Prompt的对应关系在 `batch-fingerprints.json`，不把所有Batch连成一条曲线。

## 7. 发现的问题、失败与恢复

本轮正式运行失败Batch=0、恢复重跑=0、文件损坏=0；没有触发6小时时限。恢复机制复用已有按Batch COMMITTED校验、失败attempt留证和从Prefill重跑；本轮未故意中断真实Batch测试崩溃恢复。前期磁盘/PID预检问题及解决过程保存在历史记录。

**跨BS生成轨迹变化：** 六档确实使用相同256 Prompt，但相对BS1，BS4/8/16/32/64分别有124/127/142/139/133条输出序列不同。不同Batch形状下BF16自回归计算不保证完全相同的轨迹；本轮未进一步作kernel级归因。因此跨BS负载差异包含Token轨迹变化，不能全部解释为纯Batch合并效应。这不属于同配置Collector ON/OFF对照，也没有据此声称Collector改变结果。

Task04已发现chunk256与不分块Prefill路由不同；本轮始终冻结chunk256，不推广到其他协议。无本轮OFF基线、纯kernel时间、纯PCIe带宽或能耗结论；只有一次完整repeat，不作跨硬件或独立重复统计推断。

[跨BS输出对照](../../experiments/router_trace_task05/checks/cross-bs-output-comparison.json) · [前期计划及预检历史](../../experiments/router_trace_task05/checks/stage-one-report-history.md)

## 8. 改动、实现和复现命令

新增/更新均限于 `experiments/router_trace_task05/` 和本报告：配置/计划/授权、预检及启动脚本、progress、export/restore/verify、analyze_repeat000、plot_loads、final_metrics、检查证据、统计图和备份。复用现有Collector/Decode/Parquet/NPZ/validator；33个核心文件Hash未变。gem5-src、AttAcc及Ramulator2的status/diff与任务前完全一致，保留用户已有改动，没有开发预测器或调度算法。

以下命令仅本地复验/分析；新输出目录必须不存在：

```bash
cd /home/ubuntu22/gem5
PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python \
  experiments/router_trace_task05/scripts/restore_archive.py \
  experiments/router_trace_task05/backup/router-task05-final-001.tar.gz \
  --destination experiments/router_trace_task05/restored/recheck-001 \
  --report experiments/router_trace_task05/checks/recheck-001.json

PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python \
  experiments/router_trace_task05/scripts/analyze_repeat000.py \
  experiments/router_trace_task05/restored/final-001/results/repeat-000 \
  --out experiments/router_trace_task05/analysis-recheck-001
```

图表用本地独立 `/tmp/router-task05-plot-deps` 的matplotlib3.9.2生成，安装日志保留；未改云端或采集venv锁定依赖。PNG/PDF静态产物已保存，无需临时绘图库即可查看。

## 9. 是否进入剩余两轮

**首轮数据技术验收通过；当前不执行repeat-001/002，等待单独授权。** 冻结Manifest三轮使用相同Prompt、cohort分组/排列和greedy seed20261130，Prompt分组并非跨repeat独立。若继续，应定义为确定性复现/稳定性检查，按已保存的规范化路由、weights、负载和生成Token指纹比较，不能将相同三轮作为独立统计样本。

若研究需要独立统计重复，应先重新定义采样/分组协议并单独评审，不静默修改本轮冻结配置。按本轮实测，同样的采集+云端双重验收每轮约4.42小时，额外两轮约8.85小时只是外推，需另加备份/恢复与故障余量；未启动这些运行。

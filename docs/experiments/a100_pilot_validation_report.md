# A100 80GB Qwen Router Trace Pilot 验收报告

2026-11-30，Task04。**CONDITIONAL GO：冻结chunk256与可扩展allocator协议下核心正确性、六级容量和独立备份恢复通过；正式启动仍需落实下述运行条件。** 本轮仅执行有限Pilot，未启动1,140 Batch正式矩阵，未销毁实例、清理源数据或修改硬件仿真工程。

## 1. 实际环境、权重和输入

- 单张 NVIDIA A100-SXM4-80GB，CUDA可见容量85,093,777,408 B（79.25 GiB）；MIG关闭，环境检查时没有其他计算进程。此为现场可观察状态，不是对云供应商物理隔离机制的证明。
- Driver 580.159.04；PyTorch 2.5.1+cu121 / CUDA Runtime 12.1；Transformers 4.46.3；Python 3.10.12。BF16和高效SDPA实际执行成功，禁用math attention静默回退。
- 16 vCPU，RAM 67,420,729,344 B（约62.79 GiB）、无Swap；根盘约78.62 GiB。准备后约23.27 GiB可用，低于原建议的128 GiB RAM/300 GB磁盘；本次Pilot实测进程峰值RSS约4.4 GiB，不能把建议配置写成实际租赁配置。
- 模型 `Qwen/Qwen1.5-MoE-A2.7B`，revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`。14,315,784,192参数，全BF16常驻cuda:0，参数字节28,631,568,384（约26.67 GiB）；无量化、无CPU offload。
- 8个safetensors分片、index、Tokenizer和config校验通过。镜像下载文件与独立取得的官方revision SHA256一致。模型加载、24层/60 Routed Expert/Top4/1 Shared inventory检查通过。
- Task03冻结Mixed输入256×2048，四域各25%，seed20261130；实际Tokenizer hash和input_ids保持一致。Pilot各BS只取其冻结计划中的一个Batch，不声称遍历256条输入或执行正式矩阵。
- 39个安装包、17,858个带RECORD hash文件核验通过；NumPy一个安装时重建的pyc与RECORD原字节不同，已验证其源文件hash及代码对象与重新编译精确一致，单独记录派生文件例外。没有升级锁定依赖或模型实现。

## 2. 失败现场与可复现兼容性修复

默认PyTorch allocator下，BS1/4/8全长通过；BS16短程等价通过，但全长执行后触发“至少10%显存余量”门禁：allocated峰值35,652,084,736 B，reserved峰值84,429,242,368 B，占可见显存约99.22%。没有OOM，结果没有COMMITTED标记；脚本立即停止，未直接扩大到BS32。

Trace buffer仅1,966,080 B，BS16最终KV为6,845,104,128 B；活跃张量约33.20 GiB而reserved约78.63 GiB，Prefill/Decode预留随DynamicCache增长。证据支持分配器缓存/分段利用是主要压力来源，未做Nsight逐分配归因，不能声称已测得所有临时张量来源。

显式兼容性配置：

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
```

保留原失败目录，另建 `results/allocator-expandable-v1/`，先复测BS16短程及全长，再逐级BS32/64，最后补测BS1/4/8以统一计时环境。保持BF16、2048输入、128输出、chunk256、模型和后端不变；没有放宽10%门禁。BS16复测reserved约34.14 GiB，通过门禁。BS1/4/8/16跨allocator短程路由/执行权重/witness/输出Token逐项完全一致。后续正式启动必须显式固定此环境变量。

准备阶段还发生过两个下载分片被残留curl并发续写而损坏；加载前SHA门禁阻止使用。失败分片隔离，独立range重下并全SHA通过；这是传输处理故障，不是模型版本变更。初始安装/下载失败日志均保留。

## 3. 实际Dispatch与Collector ON/OFF等价性

六组BS均执行2048输入、4输出的独立短程正确性诊断（8次Prefill+3次正常Decode+1次Probe，ON/OFF各12次forward）：OFF侧使用**未修改的上游forward**，Python局部变量观察实际TopK、执行weight及where dispatch；ON侧使用生产Adapter/Collector。没有重新计算TopK充当真实证据。

比较包含：每次forward末logits、输出Token、路由索引/执行权重、实际dispatch行/slot、Expert输入张量和行数、MoE dispatch输出张量、Shared执行记录。容差atol=rtol=0；六组全部精确一致，最大logits绝对误差为0。诊断包含CPU复制及Python tracing，**不用于性能测量**。

所有有效Trace均校验每Token四个不同Routed Expert、24层覆盖、每层每步总load=active_B×4、完整60专家零负载行、raw/Parquet/NPZ逐项一致。Shared以独立表保存，不作为第61个Routed Expert；Shared sigmoid weight没有采集，不能声称验证或导出了其权重轨迹。

## 4. Decode、EOS、Padding和Prefill协议

8次chunk256 Prefill forward仅最后一次产生第一个输出Token；Prefill不进入Decode Trace。128输出对应127次正常Decode，加一次terminal_probe只消费y128，不采样y129。独立标准128进程与带Probe进程输出完全相同、前127步路由索引和执行权重完全相同；最终allocator对照也通过。

Manifest逐forward保存 `prefill | normal_decode | terminal_probe`，Probe单独计时。CLI replay默认排除Probe；历史Python API默认仍包含，为在线使用必须显式 `include_terminal_probe=False`。未做能耗实验，不能给出真实能耗数值。

所有真实forward都检查logits形状为 `[active_B,1,vocab]`，使用v4.46.3实际支持的 `num_logits_to_keep=1`；BS64没有产生完整2048位置logits。KV最大物理长度2176（含Probe），最终BS64 KV为25.5 GiB。

固定活跃模式是忽略EOS停止的受控负载，非真实在线Serving。实际固定模式BS1/4/8/16/32/64分别有0/1/2/2/7/15个请求遇到EOS，after_eos Token记录分别0/36/45/45/345/726，metadata已标明。另一个真实greedy自然EOS模式BS4独立对照通过：请求r003在第92个输出EOS处结束，只执行91次Decode forward；第92步起active_B从4降至3，剩余请求运行到128输出，没有EOS后无效路由。

强制EOS+左Padding诊断通过：4条各2048有效Token、物理宽2056，active_B=[3,3,2,2]，退出请求不再计入负载；它不是自然采样样本。

Prefill敏感性初测：chunk256对比不分块2048，生成Token相同，但logits最大绝对差可达0.62890625，专家选择不完全相同。**两种执行协议不能混用或宣称数值等价。** 当前准入对象仅为冻结chunk256协议；同协议下Collector ON/OFF仍精确一致。追加重复诊断证明chunk256和chunk2048各自重跑时logits/路由/Token精确复现；跨协议384个Expert slot中50个ID不同、288个weight不同。差异与BF16不同形状计算和MoE路由分叉相容，但没有进一步把误差精确归因至单个kernel。

## 5. 容量与计时

下表为最终 `expandable_segments:True` 环境，每BS一个完整容量Batch的实测值；单位GiB=2^30 B、秒=10^9 ns。计时为同步阶段墙钟，包含Python dispatch/采样，不是纯CUDA kernel时间；不包含模型加载。写盘包含Parquet、NPZ及辅助文件，不含后续重读/Hash校验。

| BS | allocated峰值GiB | reserved峰值GiB | Prefill秒 | 正常Decode秒 | Probe秒 | 写盘秒 | 完整流水秒 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27.083 | 27.213 | 2.861 | 25.401 | 0.199 | 0.681 | 35.178 |
| 4 | 28.303 | 28.549 | 2.894 | 28.604 | 0.224 | 0.757 | 39.523 |
| 8 | 29.931 | 30.484 | 3.178 | 32.188 | 0.252 | 0.979 | 46.033 |
| 16 | 33.185 | 34.139 | 3.566 | 37.971 | 0.295 | 1.132 | 56.304 |
| 32 | 39.695 | 42.086 | 4.496 | 45.051 | 0.347 | 1.846 | 73.017 |
| 64 | 52.716 | 56.465 | 6.792 | 52.874 | 0.415 | 3.231 | 100.949 |

各组无OOM且≥10%allocator/结束时driver余量门禁通过；Driver 200ms采样峰值是下界，完整allocator峰值另存manifest。各阶段reserved包含缓存，不能直接当活跃张量或KV。BS64 Prefill allocated约51.63 GiB，正常Decode约52.70 GiB，终点含buffer约52.72 GiB；参数26.67 GiB和最终KV25.5 GiB有直接张量字节依据，剩余部分并未通过独立分配profiler逐项分解。

## 6. 采集和写盘开销

每BS先丢弃1个预热pair，再做3个交替顺序OFF/ON pair；所有配对输出Token一致。两侧同模型、输入、BF16、后端、seed和allocator。以下均为测量pair中位数，写盘不在配对计时内。

| BS | Prefill OFF/ON秒 | 正常Decode OFF/ON秒 | 正常Decode相对开销 | 整体相对开销 | allocated峰值增量MiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.587/2.700 | 25.453/25.917 | 1.82% | 1.84% | 2.999 |
| 64 | 6.470/6.520 | 52.869/53.120 | 0.86% | 2.34% | 7.498 |

BS1 Trace物化约0.048–0.049秒，批量转存/转换/list约0.034秒、CPU行构造约0.014–0.015秒；BS64分别约0.862–1.057秒、0.060–0.067秒和0.799–0.988秒。当前主要物化成本在CPU对象构造，没有据此改动采集算法。三pair存在时间噪声，BS1一组ON正常Decode比OFF略快，不能把单次负开销解释为加速。

容量样本全部Parquet文件大小BS1/4/8/16/32/64分别82,692 / 181,812 / 297,007 / 513,514 / 957,674 / 1,856,811 B；NPZ分别16,126 / 33,542 / 45,473 / 59,067 / 73,085 / 87,772 B。写盘时间包括Python表构造、压缩和其他文件，不能用这些数值声称磁盘峰值带宽。BS64 Parquet字节/整个writer时间约0.575 MB/s，仅是当前流水有效写入率。

生产Collector不按Token/Expert做D2H；按Batch缓冲后批量物化。`bulk_transfer_and_list_wall_ns`包含GPU concat、转存、dtype转换及tolist，不能称为纯PCIe时间；`row_construction_wall_ns`另记。原始模型dispatch和自回归采样本身仍有同步行为，未使用Nsight逐kernel同步审计。

## 7. 正式矩阵成本估算（未执行）

按每组容量样本 n=1 乘以3×256/BS计算：Prefill 0.950小时，正常Decode 8.786小时，两者合计 9.735小时同步模型阶段墙钟。Probe另 0.069小时，Trace物化 0.031小时，writer 0.250小时，聚合/重读/Hash/最终批次校验 2.320小时；完整串行采集流水约 **12.41小时**。

仅按20–30%恢复/波动余量为14.9–16.1小时，再加三次进程加载/快照检查、结果搬运和人工验收，建议初始正式租期预算 **16–18小时**，有续租能力。单价未提供，不编造金额。没有单独测纯GPU忙时，此估算适用于当前Python/同步writer流水，不能称为精确GPU kernel小时。每组仅一个prompt batch容量样本，其他prompt和服务器负载可能改变速度。

三repeat预计Parquet 196,842,612 B、NPZ 28,832,760 B，批次全部文件 478,681,464 B（约478.68 MB）；另加输入包、源码、日志、失败attempt和备份。保留至少原规划30 GiB结果空间及独立备份余量；当前服务器根盘余量低于原推荐，进入正式矩阵前应重新检查，不自动清理已有证据。本次144,512,627 B归档加回执/日志回传24.08秒，约6.00 MB/s；按相同链路估算478.68 MB批次产物约80秒，另计打包/重读/校验，建议回传验收预留10–20分钟。网络吞吐会波动，此为一次实际传输测量。

每repeat独立Batch数256/64/32/16/8/4，总380；三repeat总1140。冻结固定活跃协议包含144,780次正常Decode+1,140次Probe，以及9,120次chunk Prefill。含Probe的Routed raw为56,623,104行，完整零负载聚合210,124,800行；Shared raw另14,155,776行、Shared aggregate另3,502,080行。若只回放127步正常Decode，Routed raw为56,180,736行、aggregate208,483,200行。自然EOS模式不能沿用固定活跃计数。

## 8. 备份、恢复与产物完整性

云端完整校验通过，导出归档144,512,627 B，共1,718文件（含Hash清单自身，清单覆盖1,717文件），SHA256：

`655c9cb39c79495c085e40c5dc9dc51e971f9709980983fdbffe59e4e9e6b21c`

用户确认的持久化位置：`/home/ubuntu22/gem5/experiments/router_trace_pilot_task04/backup/`。归档及回执保留；解包备份位于 `backup/cloud-export/`，独立恢复位于 `restored/`。两棵树均逐文件Hash通过，192个Parquet、24个NPZ重读通过，24个COMMITTED Batch全语义验证通过；排除Probe的Expert回放逐Batch hash完全一致。两次解包及全量验证约197秒。另保存[BS64单Expert正常Decode回放](../../experiments/router_trace_pilot_task04/expert-replay-bs064-layer0-expert0.json)，含连续127点，Probe排除。

唯一未提交attempt为默认allocator下的BS16失败现场，已完整备份且明确标失败，不误报完整矩阵。兼容性重跑使用新环境目录，从Prefill开始，未拼接失败Batch中途状态。Task03 Mock中断恢复机制仍保持原测试通过；本轮未故意中断真实GPU Batch验证进程崩溃恢复。

证据： [备份/恢复回执](../../experiments/router_trace_pilot_task04/backup-restore-final.json)、[备份校验](../../experiments/router_trace_pilot_task04/backup-validation.json)、[独立恢复校验](../../experiments/router_trace_pilot_task04/restore-validation.json)、[实测汇总](../../experiments/router_trace_pilot_task04/measurements/pilot-measurements.json)。环境快照、模型来源/hash、输入/源码、启动命令和完整执行/失败日志在归档中；模型文件本体可按固定官方hash重新准备。

云端原始数据和模型保留，没有销毁实例。完整权重、wheel缓存和损坏分片二进制不回传；官方来源、所有模型SHA、损坏证据、修复日志、锁文件、源码、固定输入和结果均进入归档。不能把同一云实例上的第二目录称为独立备份。

## 9. 本轮改动和验证

Router Trace改动：`pilot.py`、`collector.py`、`artifacts.py`、`cli.py`、`decode.py`、README、VALIDATION；新增 `reference.py`、`tests/test_pilot_task04.py`。用途为独立真实Dispatch参考、精确等价诊断、Forward边界/计时/内存证据、Probe回放过滤、失败与写盘验证记录。没有修改上游Transformers安装源码或模型数值算法。

本地任务目录新增Pilot配置、单Batch/逐级/开销/恢复脚本、下载/安装证据、Hash、测量和备份；详见 `experiments/router_trace_pilot_task04/changes-task04.json`。gem5-src、AttAcc和修改版Ramulator2的status/diff与任务前逐字节一致，原根README修改保留。

CPU回归在本地和云端锁定环境均33/33通过；`pip check`通过；最终实际运行命令和日志以备份中的每次run `plan.json`、`launch-environment.json`、process JSON、logs为准。没有运行MTS/WFA、能耗模型或硬件仿真修改。

## 10. 最终准入与下一步

**结论：CONDITIONAL GO。** 已具备在以下条件下进入Task05的技术依据，本轮在Pilot及报告交付后停止，不自动启动正式矩阵。

1. 正式配置明确固定 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、BF16、chunk256、2048输入/128输出及当前锁定模型/依赖/高效SDPA。默认allocator未通过BS16显存余量；不能沿用未设置变量的旧命令。
2. 将研究结论限定为冻结chunk256的受控固定活跃Batch协议。chunk256与不分块路由不同（50/384 slot差异），目前没有完整kernel级归因；若Task05目标要求等价于不分块Serving，必须先另行诊断，当前报告不授权这种扩展结论。
3. 正式启动前重新检查磁盘空间并落实原规划至少30 GiB结果余量、独立备份和16–18小时初始运行预算；当前根盘空闲低于原推荐，未经用户授权不清理已有失败证据或模型。
4. 24个有效Pilot Batch及短时连续开销测试不是1,140 Batch长期稳定性证明。Task05保留分批提交、失败停止、Hash和回传校验，模型计算/Probe/采集/写盘分开统计。

尚未测试或不作结论：纯CUDA kernel时间、纯PCIe传输带宽、能耗、Nsight逐分配归因、全256 Prompt在各BS下的真实吞吐分布、完整矩阵长期稳定性、跨硬件/其他精度/其他Prefill协议的路由一致性。自然EOS真实BS4和强制EOS/Padding已覆盖，但未测试在线补新请求的Serving调度。

最小下一步：由用户明确下达Task05，冻结正式启动环境和空间/预算，再运行正式采集。服务器仍保留，GPU任务已停止；本轮没有销毁实例，也没有自动启动任何正式Batch。

# Task05 repeat-000：正式采集与验收记录

2026-11-30（Asia/Shanghai）。**当前状态：用户已明确授权，repeat-000正在采集 / RUNNING；尚未完成全轮验收。** 正式CLI于北京时间21:30:27启动，仅运行380个Batch；未启动repeat-001/002。磁盘扩容后的现场门禁、依赖/模型/输入Hash和预算确认均通过。最新进度见云端日志；独立回传的128个Batch已通过本地Hash与完整恢复校验，但这是部分备份，不是全轮完成证明。

下方第1—8节保留启动前规划与历史检查记录，其中“未授权”“0/380”“磁盘不足”等均为当时状态，已由第9节启动记录取代。全轮完成后将据实际产物更新本报告。

## 1. 启动前实测门禁

最终云端预检为UTC 13:19:32，即北京时间21:19:32；正式启动前必须重新检查，不能把此快照当长期有效凭证。

| 项目 | 结果 | 证据与限制 |
|---|---|---|
| GPU | 通过 | A100-SXM4-80GB、MIG Disabled，检查前无其他计算进程；nvidia-smi报告free 81,152 MiB（79.25 GiB），与PyTorch字节报告存在显示取整差异 |
| Driver/CUDA/PyTorch | 通过 | Driver580.159.04，Runtime12.1，torch2.5.1+cu121；已有小型BF16/高效SDPA检查成功，未加载Qwen |
| 依赖与源码 | 通过 | Transformers4.46.3；39个锁定包版本全部一致，pip check通过；33个采集源码文件与Pilot版本一致，upstream modeling源码SHA固定校验通过 |
| Allocator | 通过（启动环境） | 登录shell没有默认设置；预检和新入口显式固定 `expandable_segments:True`，不会依赖交互shell隐式继承 |
| 模型/Tokenizer | 通过 | CPU重算8个权重分片、index、config、Tokenizer SHA256，与已核验官方固定revision的Pilot证据一致 |
| Mixed输入/分组 | 通过 | 256条，每条2048有效Token；现有工作负载bundle全Hash通过；六份Manifest与实际CLI计划逐Batch、Prompt索引及ID一致 |
| 结果盘空间 | **失败** | `/data`所在overlay空闲约23.000 GiB，低于30 GiB，约缺7 GiB；未修改门槛、未删除数据 |
| 独立备份 | 通过（目标可用） | 本地工程Task05 backup目标约307 GiB可用，与云GPU实例独立；Task04归档及备份/恢复树各1,717文件Hash再次核对一致 |
| 日志/恢复 | 就绪 | 复用CLI独立Batch COMMITTED、失败attempt保留、新attempt从Prefill重跑、run_hash恢复保护；新入口保存预检、授权、命令、日志及exit记录 |
| 当前费用/剩余预算 | **待确认** | SSH没有供应商账单数据；单价/币种、当前累计费用或计费起点、剩余时长/金额均未提供，不估造当前花费 |
| 用户正式启动授权 | **尚未取得** | 当前消息仅授权阶段一；所有准入门禁通过后，须针对本计划单独明确授权repeat-000 |

证据：[最终预检](../../experiments/router_trace_task05/checks/preflight-002/preflight.json)、[实际环境](../../experiments/router_trace_task05/checks/preflight-002/environment.json)、[模型Hash](../../experiments/router_trace_task05/checks/preflight-002/model.json)、[本地备份复核](../../experiments/router_trace_task05/checks/local-readiness.json)、[源码Hash补充检查](../../experiments/router_trace_task05/checks/upstream-source.json)。

首轮预检曾将自身CUDA上下文误报为外部GPU进程（nvidia-smi宿主PID不同于容器PID）。保留preflight-001失败日志；改为CUDA初始化前检查占用，preflight-002该项通过。未忽略真实外部进程，也未放宽磁盘门禁。

## 2. 冻结协议与运行范围

- Qwen/Qwen1.5-MoE-A2.7B，revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`。
- Transformers4.46.3、torch2.5.1+cu121、全BF16、单A100-SXM4-80GB。
- `CUDA_VISIBLE_DEVICES=0`；`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- 高效SDPA仅允许FLASH_ATTENTION/EFFICIENT_ATTENTION，禁止math静默回退；末Token logits。
- chunk256、2048有效输入、128输出、greedy、seed20261130；四域各25%的冻结Mixed256 Prompt。
- 固定活跃Batch、忽略EOS停止；after_eos保留。没有将此协议等同于在线Serving。
- 原始观测保留终点Probe；正式分析和在线Replay默认只用127个normal_decode step，Prefill及Probe均不混入正常生成时延/能耗。没有能耗模型或能耗测量。

新配置只改变experiment_id以隔离Task05结果；保留原配置repeats=3，**入口和CLI参数硬编码 `--repeat-id 0`**，本次仅选380 Batch。配置不等于启动了三轮。新入口校验完整run_hash，修改配置/源码/Prompt后拒绝沿用计划。

[正式配置](../../experiments/router_trace_task05/config/repeat000.json) · [冻结Batch对照计划](../../experiments/router_trace_task05/checks/frozen-batch-plan.json) · [CLI dry-run计划](../../experiments/router_trace_task05/dry-run/plan.json)。

Run hash：`7c1d3fd26f76d54214004fb4d7a457fb66db68be47fb4cd992459ac985ae6df0`。

| BS | 独立Batch | 正常Decode forward | Probe | Routed原始行（含Probe） | 全零负载聚合行（含Probe） | Pilot外推流水分钟 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 32512 | 256 | 3145728 | 47185920 | 150.09 |
| 4 | 64 | 8128 | 64 | 3145728 | 11796480 | 42.16 |
| 8 | 32 | 4064 | 32 | 3145728 | 5898240 | 24.55 |
| 16 | 16 | 2032 | 16 | 3145728 | 2949120 | 15.01 |
| 32 | 8 | 1016 | 8 | 3145728 | 1474560 | 9.74 |
| 64 | 4 | 508 | 4 | 3145728 | 737280 | 6.73 |
| 合计 | **380** | **48260** | **380** | **18874368** | **70041600** | **248.28** |

另有3040次chunk Prefill；Shared原始4,718,592行、Shared聚合1,167,360行。排除Probe后Routed原始18,726,912行、聚合69,494,400行。不同Batch的step均从1重新开始，按experiment/repeat/mode/BS/batch/attempt隔离，不拼接时间序列。

现有CLI按Prompt cohort重新生成计划，并不直接解析Batch Manifest。因此新增CPU校验将全部实际计划与六份冻结Manifest逐条比对，包含prompt_ids、prompt_indices、batch_uid、repeat和step_start；本次对照全部通过，不替换已有分组。

## 3. 成本与磁盘处理计划

Task04每BS一个容量样本外推，repeat-000串行采集流水约**4.14小时**；不是本轮实测，不是纯CUDA kernel时间。加入20–30%波动、加载、首轮验收/回传，建议准备**6小时**预算。本次可审核入口按至少6小时可用预算准备；如用户指定不同预算，应先重新审查本计划，不能默认为无限预算。

预计Parquet65,614,204 B、NPZ9,610,920 B，批次全部文件约159,560,488 B；另有日志、源码/输入和失败attempt。不因预计文件小而绕过30 GiB门禁。成本公式为新增预留费用≈6×每小时单价；已发生费用单独记录，不从SSH uptime推断账单。

`/data/router-task04/range-repair-001/`占约14.90 GiB，属于Task04下载修复隔离的分片/中间文件。Pilot备份包含其Hash及错误证据，**没有备份这些大二进制本体**，不能宣称它们已完整备份可任意删除。wheel缓存等同样未被自动清理。

可选处理方式：扩容/挂载新的用户专用结果盘，使启动时至少30 GiB可用；或由用户明确指定可归档/删除的冗余下载文件，先落实保留要求再处理。共享`/model`虽显示大容量，其租户权限/用途未确认，不擅自写入，也不把tmpfs用作持久化结果盘。当前不执行任何清理。

预算信息已询问，仍待回复；**即使之后提供预算或解决磁盘，也不自动视为正式启动授权。** 实例未关闭，停止采集并不意味着供应商停止计费。

## 4. 可审核入口与恢复规则

云端工作区：`/data/router-task04/workspace`；计划输出：`/data/router-task05/results/repeat-000`（尚未创建正式运行）。脚本目录：`experiments/router_trace_task05/scripts/`。

```bash
# 本轮只执行过计划/预检。此命令默认只显示计划，不加载模型。
cd /data/router-task04/workspace
/opt/router-trace-venv/bin/python experiments/router_trace_task05/scripts/launch_repeat000.py

# 单独重做预检；输出目录必须新建，不会采集Batch。
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONDONTWRITEBYTECODE=1 /opt/router-trace-venv/bin/python \
  experiments/router_trace_task05/scripts/preflight.py \
  --out /data/router-task05/checks/preflight-NEXT
```

只有门禁全部通过且用户明确授权后，才创建记录实际用户授权出处、计划run_hash、repeat_id=0、有效期和实际预算的授权文件。**当前没有approved=true授权文件。** 届时可审核命令为：

```bash
/opt/router-trace-venv/bin/python experiments/router_trace_task05/scripts/launch_repeat000.py \
  --execute --authorization /data/router-task05/authorization-repeat000.json
```

新入口复核本地备份可用回执（24小时内）、用户授权有效期与预算，重新执行现场预检，之后才调用现有CLI。未经授权执行的反例测试已经在加载模型前拒绝。若预算时限到达会停止本次采集进程，保留已提交Batch和未提交attempt，不自动销毁实例；这是进程时限保护，不是供应商账单控制。

**禁止使用旧 `experiments/router_trace_workload_v1/scripts/run_full.sh`**：它会循环0/1/2三轮，与本轮逐阶段授权要求不符。没有修改旧文件，也没有执行它。

每Batch复用现有write_batch/validate_batch：Top4互异、24层、60专家含零负载、raw/aggregate/Shared/NPZ一致、重读和Hash通过后才写COMMITTED。错误停止时保留error.log/failure.json及attempt。确认原因并重新获准后，可用同一新入口加 `--resume`；旧COMMITTED先验、未完成Batch新attempt从Prefill开始，不保存/拼接中途KV状态，run_hash不符拒绝恢复。

正式首轮结束仍须完成下一节数据验收与独立恢复；不能仅看CLI退出码就启动下一repeat。

## 5. 首轮数据验收与分析规格（尚未执行）

验收对象严格对照380个计划身份：BS1/4/8/16/32/64分别256/64/32/16/8/4个唯一COMMITTED，缺失、重复、错误Prompt列表、额外repeat都拒绝。检查所有Token Top4互异，24层完整、active_B×4守恒、完整60专家含零值、Shared独立、原始与聚合完全一致；所有Parquet/NPZ及Hash重读通过。Probe和normal_decode边界、EOS continuation、输出128不出现y129继续使用已有validator。

分析默认排除Probe，保留每个独立Batch身份：

- 平均激活专家数：每BS对 `(batch, normal_step, layer)` 的 `sum(load>0)` 求均值，同时保留逐层统计。
- 零负载比例：对应60专家负载单元中load=0的比例，明确分母 `batch_count×127×24×60`。
- Expert Token Load分布：逐BS保存0…BS整数直方图，包含零值；不得用uint8累加总量。
- Expert×Decode Step热力图：默认每BS选冻结计划第一个Batch、物理Layer0，绘制60×127；标注batch_id/repeat_id，不把380Batch连成一张假连续图。
- 固定Layer/Expert序列：例如物理Layer0、Expert0，每Batch独立127点；导出Prompt ID和Batch身份，可明确选择其他层/专家。
- EOS比例分别报告：正常Decode输入记录中after_eos的比例，以及生成输出中首次EOS之后Token的比例；两个分母不同，Probe均不计入前者，不能混为同一指标。

这些统计、热力图和首轮实际性能目前均**未生成**，不会用Pilot样本替代正式数据。只做工作负载分析，不开发迁移/预测/在线调度算法。

正式运行后把结果复制到用户本地工程 `experiments/router_trace_task05/backup/`，另在 `restored/` 独立恢复，逐文件SHA、380Batch语义、Parquet/NPZ和Expert回放再次通过。当前这两个目录仅为准备好的目标，**尚无正式Trace备份**。Task04原始备份/恢复数据不覆盖。

## 6. 重复实验的统计解释

三轮使用相同256 Prompt池、相同cohort分组/排列、同greedy seed20261130；**Prompt分组并不跨repeat独立**，只在各自进程、输出目录和repeat_id上隔离。跨BS也使用同一Prompt池。已有Manifest明示确定性复现政策，不更换比例、排列或seed制造虚假新样本。

如果以后获准repeat-001/002，先按同batch/prompt/layer/step规范化比较Token、索引/weights、负载tensor hash，去掉experiment/repeat/路径等身份字段后判断是否完全重复。完全相同的三份Trace只能用于确定性复现/稳定性验证，不能当三倍独立统计样本；出现差异需定位精度/后端/输入/版本或非确定性来源。

**当前不允许执行剩余两轮。** 只有首轮完整验收、独立备份恢复通过且取得新的阶段授权后再决定是否有必要执行。

## 7. 当前交付与实际结果

| 报告项 | 本轮实际状态 |
|---|---|
| 运行配置 | 已冻结并dry-run验证；未用于正式模型运行 |
| Batch完成数量 | **0/380** |
| 正式运行总耗时/GPU峰值/Trace大小 | 尚未产生；预检耗时和小型SDPA不能代替正式数值 |
| 全部正确性检查 | 计划、输入/模型/源码Hash检查通过；380Batch数据验收未执行 |
| 失败/恢复记录 | 磁盘门禁失败；首次PID误判已修正并保留日志；没有正式失败Batch |
| 数据备份 | Task04证据再次Hash复核通过，Task05独立目标可用；正式数据备份待运行后执行 |
| 不同BS负载统计 | 未生成，分析口径已确定 |
| 剩余两轮 | 未授权，禁止自动启动 |

新增文件均在 `experiments/router_trace_task05/`及本报告：独立配置、380Batch计划、预计成本、预检证据、授权检查入口和负例测试。不修改Router Collector/模型数值实现，不修改AttAcc、Ramulator2、TokenStack或gem5模块。核心Collector沿用Task04已经通过33项CPU回归及真实Pilot的版本，本阶段没有改动它，也未无故重复GPU实验。

**下一步先解决：** 结果盘≥30 GiB；确认当前计费单价/累计费用/剩余预算。然后重跑现场门禁，向用户展示最终可启动状态，再取得明确的repeat-000启动授权。

## 8. 21:26 扩容后补充（北京时间）

用户确认预算足够。现场复核 `/data` 可用75,389,714,432 B（70.21 GiB），达到30 GiB门禁；文件系统可见总容量约127.83 GiB，供应商标称150 GB与文件系统可见容量口径不同。GPU空闲，无计算进程。上文23 GiB及预算待确认是此前检查历史，已由本节更新；具体单价/累计费用未披露，不编造金额。

首轮380 Batch预计采集流水4小时8分钟；加最终全量验收、回传恢复及波动，规划5–6小时。建议定时关机设为**实际正式启动后7小时**，留出异常处理余量；这是估计，不保证在故障时限内完成。尚未启动，不从本次沟通时间开始计算；没有设置关机任务。实例销毁仍须确认独立备份恢复完成。

## 9. 已授权正式启动（后续验收完成后更新结果）

用户明确回复“授权启动”，授权范围仅repeat-000的380 Batch及其验收/分析/备份。预算采用用户“预算足够”的明确确认，不伪造未披露单价/金额；入口保留6小时运行时限保护，后续repeat仍未授权。

所有启动时现场门禁通过。实际正式CLI启动为2026-11-30 21:30:27北京时间；建议7小时关机窗口为2026-12-01 04:30北京时间。没有设置关机任务。前述BLOCKED/NOT STARTED内容保留为阶段一历史，不能据此误判当前运行状态。正式结果和统计将在首轮完成验收后填写，不用Pilot样本顶替。

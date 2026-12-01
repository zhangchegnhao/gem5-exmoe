# Router Trace 当前执行手册（Task 03）

2026-11-30。以下为已实现接口，替代Task01命令草案。本轮仅执行CPU准备与Mock；所有GPU命令供下一次人工启动。模型固定Qwen1.5-MoE-A2.7B revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`，BF16、Transformers4.46.3、torch2.5.1+cu121、单张完整A10080GB。

## 1. 搬运与第一条命令

将 `benchmarks/router_trace/`、`benchmarks/a100/common.py`、`benchmarks/a100/collect_env.py`、`experiments/router_trace_workload_v1/` 一同放在云机仓库根。推荐Python3.10/Ubuntu22.04、新虚拟环境、16vCPU/128GiB RAM/300GB NVMe。现有package.py可打包工具，但冻结工作负载目录必须另外带上。先安装环境（拒绝覆盖）：

```bash
bash benchmarks/router_trace/bootstrap.sh cuda /opt/router-trace-venv
```

**Pilot第一条检查命令**（在包根，环境安装后，输出文件必须不存在）：

```bash
CUDA_VISIBLE_DEVICES=0 /opt/router-trace-venv/bin/python -m benchmarks.router_trace.cli check-env --require-cuda --out /data/pilot-env-001.json
```

先验证输入包：

```bash
/opt/router-trace-venv/bin/python experiments/router_trace_workload_v1/scripts/verify_bundle.py
```

现场才准备固定revision的完整8个safetensors shard及index/config/tokenizer；不取PyTorch二进制另一套权重。保留下载日志、模型LICENSE和snapshot_provenance.json；目录用revision名或带正确provenance。离线check-model检查index、所有键/形状/BF16参数数和文件hash，Tokenizer必须与输入清单一致。本地Task03没有执行权重下载。

在供应商允许的下载途径准备好 `/data/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9` 后，一次显式启动Pilot：

```bash
bash experiments/router_trace_workload_v1/scripts/run_pilot.sh /opt/router-trace-venv/bin/python /data/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 /data/router-pilot-001
```

输出目录必须新建；脚本记录launch.log、environment/model-check、nvidia-smi采样；按smoke→capacity执行，任一失败立即退出，保留所有已提交Batch。**不会启动正式矩阵。** 可单独运行下方CLI分阶段诊断，无需改模型/长度/精度。

## 2. Phase A–G Pilot严格验收

| Phase | 实际命令/配置与检查 | 成功条件与证据 |
|---|---|---|
| A BS1 Smoke | frozen/config/qwen_smoke.json，2048输入、4输出+探测，audit=true | 环境全卡A10080GB、cu121/BF16/高效SDPA；24层×60 routed×Top4/shared1；实际checkpoint来源 |
| B Dispatch Hook | Smoke的raw/witness/validation/step1 CSV | 每token4个不同expert，所有24层，逐slot实际where映射、expert输入行数吻合；Shared独立；全60个零/非零专家完整 |
| C 采集开关等价 | Smoke自动原生forward vs adapter、逐次末Token logits和输出ID精确比较 | pilot_equivalence.json passed；任何不等立即停止，不用容差掩盖TopK整数分叉 |
| D 逐级容量 | capacity按BS1→4→8→16→32，各一个完整128输出/128观测batch | Prefill8×256，decode1…128、终点仅1次、无y129；active_B×4守恒；peak reserved≤90%物理显存，batch末driver free≥10% |
| E BS64 | 同一capacity配置最后一级64，stress配置可单独复现 | 同时64请求、2048prompt、BF16、T2176；实际num_logits_to_keep=1且logits形状[B,1,V]；无完整sequence logits、无math回退/offload；人工检查驱动采样峰值≤90%并保留采样局限 |
| F 采集/写盘开销 | capacity --measure-overhead：每B原生off/on 1预热pair丢弃+3测量pair，次序交替，再正常落盘 | 每pair生成ID一致；overhead.json报告wall/相对差/阶段/allocator峰值；manifest报告Prefill、Decode/采样、物化、聚合校验、写盘ns；时间范围不混淆 |
| G GPU小时估算 | summarize_pilot.py读取全部六级COMMITTED与memory/timings | 输出pilot_summary.json，按Σ(256/B)qB×3/3600；另加3次加载、最终重新读取/hash验证、传输、启动及20–30%余量；按实际价格决定续租 |

默认Phase F与D/E同次脚本执行，每B共8次诊断运行+1次正常产物运行；不是仅6个batch的Pilot成本。若超出2–3小时初始窗口，应停止扩展并保存结果，按测得速度申请新预算，不自动延长。首小时小B仍无法通过应停止向大B推进。

时间口径：阶段边界CUDA同步的perf_counter_ns墙钟，Prefill含首Token采样、Decode含自回归采样/主机控制；不是纯kernel时间。artifact_write_wall_ns不含随后重新读取校验/hash/commit，这部分需另加总运行墙钟余量。单batch外推只是初估，正式租期前用同B更多batch观察波动；不能把3个开销pair当3个新数据统计样本。driver memory每200ms采样仅提供峰值下界，PyTorch allocated/reserved是allocator真实峰值，二者分别记录。

脚本自动门禁之外，Pilot人工验收还必须检查：小B chunk256与unchunked的末logits/路由敏感性；相同输入新进程重复Token/route/N的首次分叉；自然EOS状态与cache压缩；驱动峰值及host RSS、实际Parquet bytes/row；一个真实batch备份恢复。若EOS没有自然触发，标记“该真实样本未覆盖”，不伪称通过。CPU已覆盖EOS/padding，但不替代GPU真实模型验证。不能把capacity诊断样本并入正式repeat。

## 3. 失败、停止与兼容性处理

任一源码/hash/配置/依赖不符、输出等价不符、路由计数异常、OOM、显存余量不足、文件损坏、无效层/step，立即停在当前阶段。无COMMITTED的attempt不得参与统计，保留error.log、failed manifest及环境。模型加载/Smoke等价前失败可能只有run级error.log，没有batch manifest；不可用缺失字段判断“没有OOM”。

BS64失败时先保存完整错误、allocator峰值（可取得时）、nvidia-smi CSV、attention后端、Prefill summary、模型/source hash。按顺序排查末logits API是否生效、SDPA回退、DynamicCache旧新副本、CPU物化内存、Trace缓存。只允许先修复实现错误；若需统一改变chunk等协议，建立新配置版本、保存原失败、从BS1重新验证所有BS；不静默降低精度、Prompt长度、模型或Batch Size，不自动offload。

若配对开关改变生成ID，停止正式采集并定位首个分叉；不会以统计均值相近替代数值等价。模型加载成功不是完整Pilot成功。pilot_summary的状态仍为pending_manual_acceptance，不自动授权正式实验。

## 4. 正式矩阵（只在Pilot人工验收之后）

```bash
bash experiments/router_trace_workload_v1/scripts/run_full.sh /opt/router-trace-venv/bin/python /data/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 /data/router-full-001
```

脚本三次调用 `run --repeat-id 0/1/2`，每次一个新进程/独立目录，各380个batch。完全相同的256Prompt、固定顺序/分组/seed，评估确定性和运行波动，不增加独立样本量。每batch独立reset KV/collector/状态，step从1开始，不拼接跨batch序列。完整键experiment/repeat/mode/batch；batch_id包含BS/cohort/group，batch_uid含repeat。

fixed_active忽略EOS停止，128输出+127正常Decode+1终点探测。首EOS记录first_eos_position，后续输入after_eos=true；末次不采样y129。自然EOS另建mode与experiment版本，不补充请求，active_batch_size随终止下降，实际观测步数可小于128；不得用固定矩阵行数验收自然模式。Padding依mask和生命周期判定，pad/eos同ID不能直接滤除合法EOS输入。

重复执行相同full命令可恢复：已有plan目录用--resume，源码/config/input/run_hash变化拒绝恢复；已提交batch全量校验后跳过，不完整batch从Prefill重跑为attempt-N+1。保留所有失败attempt，禁止把两截Decode拼成一条。其他配置、数据集/manifest和输出可用通用CLI显式指定：

```bash
/opt/router-trace-venv/bin/python -m benchmarks.router_trace.cli run --config experiments/router_trace_workload_v1/frozen/config/qwen_full.json --prompts experiments/router_trace_workload_v1/frozen/prompt_manifest.json --repeat-id 0 --out /data/plan-only-001 --dry-run
```

此命令只校验并输出380条计划，不加载模型/CUDA。dataset_id由config和manifest一致性检查，拒绝错配。

## 5. 备份、恢复与销毁前检查

先停止writer，source必须静止。使用已配置的独立挂载存储目标（下面路径仅示例，**远端目标尚待配置**）：

```bash
/opt/router-trace-venv/bin/python -m benchmarks.router_trace.cli backup /data/router-full-001/repeat-0 /mnt/independent/router-full-001-repeat0
```

repeat1/2及Pilot分别备份；配置/输入/环境/source/provenance在run内，同时单独保存整个冻结工作负载包。备份目标必须不存在且不是source子目录；脚本复制后逐文件SHA核验、重新加载Parquet/NPZ校验所有committed batch；重复备份保留旧receipt并写编号新receipt。备份允许包含partial run，但partial不能伪称矩阵完整。

恢复到第三个新目录，按receipt对所有文件重新核验SHA，运行 `cli validate RESTORED_RUN --require-checkpoint`；partial run先对每个COMMITTED attempt单独validate，再在相同工具源/config/input下--resume，最后整run validate。恢复后 `cli replay ATTEMPT --layer 0 --expert 0 --out NEW_JSON` 应只产生该独立batch的连续step负载。

销毁云机前必须全部满足：独立目标真实存在且不随实例删除；所有已完成及失败证据已备份；目标端hash全部一致；完整矩阵与计划一致或明确partial；Parquet/NPZ重读成功、Expert序列可重建；Tokenizer/Prompt/源数据/许可/配置/依赖/代码/环境/命令齐全；无仍在写入或等待上传数据。只有独立目录的本地模拟不满足云机销毁条件；不能删除唯一副本。资源停止与持久盘计费由用户现场确认，本任务没有执行租赁、释放或云端备份。

## Task04 实测补充：正式运行前的环境条件

真实Pilot最终结论与完整证据见 [a100_pilot_validation_report.md](a100_pilot_validation_report.md)。默认allocator在BS16全长运行触发reserved显存余量门禁；保留失败现场后，显式使用以下配置，BS1/4/8/16/32/64完整2048+128容量均通过：

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

必须保持已验证BF16、Transformers4.46.3、torch2.5.1+cu121、Prefill chunk256、末Token logits、固定模型/Tokenizer revision。chunk256与不分块Prefill的路由不是数值等价，不能静默替换。正式启动前重新检查空间、预算、环境变量和独立备份目标；不要重跑Task04已存在输出目录，不要自动启动原full示例。

Task04单项Pilot复现入口为：

```bash
# 在云端冻结workspace，使用新的输出根或新实例；入口拒绝覆盖已有结果。
/opt/router-trace-venv/bin/python experiments/router_trace_pilot_task04/scripts/run_one.py short 1 --allocator-expandable
```

Probe不属于第129个输出Token，不进入正常生成延迟；默认CLI Expert replay排除Probe。正式Task05仍需用户单独下达任务，本次没有启动1140 Batch矩阵。

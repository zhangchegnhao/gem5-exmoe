# A100 Pilot 准入验收报告

2026-11-30，Task03。**本地工程准入已满足，可以租赁短时完整A10080GB开展Pilot。正式六组实验尚未准入。** 本轮没有下载完整Qwen权重、租赁资源或执行GPU实验；没有修改gem5/AttAcc/Ramulator2/TokenStack。

## 1. 已完成的检查

- 读取并沿用原五份规划文档和Task02实现，用户已确认百科/新闻/数学题解/代码各25%，每域64条。
- 冻结实际256条Prompt：所有input_ids长度和有效长度均为2048，合计524288 Token，padding=0、特殊Token ID=0，256个不同内容hash。逐span从原文重编码完整还原；独立第二次构建14个文件逐字节相同。
- 固定Qwen Tokenizer revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`及每文件SHA；数据源commit/原标识/许可/取样seed20261130/截断规则完整保留。
- CPU测试 **30/30通过**：含原25项、uint8/uint32兼容与溢出拒绝、采集开关计时、repeat隔离、嵌套备份回执保留。pip check通过。CPU覆盖Prefill、127/128边界、EOS、Padding、TopK/Shared、零负载、聚合及恢复；不等于真实checkpoint已验证。
- 完整Mock在独立目录恢复后125个文件hash一致，5个committed batch重新读取Parquet/NPZ校验通过；原已提交Batch不变、失败attempt不变，未完成Batch从Prefill新建attempt-001后完成，Expert Load序列可回放。
- NPZ负载采用uint8，每专家最大≤64可无损；BS64×Top4总量256使用较宽整数求和，溢出拒绝。Parquet保持uint32，历史uint32 NPZ兼容。
- Pilot脚本、独立三进程repeat脚本、运行参数、日志/失败保留、完整性检查和备份命令就绪，未运行GPU路径。

## 2. 冻结产物与输入检查

[工作负载说明/许可](../../experiments/router_trace_workload_v1/README.md) · [Prompt Manifest](../../experiments/router_trace_workload_v1/frozen/prompt_manifest.json) · [数据配置/源版本](../../experiments/router_trace_workload_v1/frozen/dataset_config.json) · [逐Token完整性报告](../../experiments/router_trace_workload_v1/frozen/integrity_report.json) · [重建一致性](../../experiments/router_trace_workload_v1/reports/reproduction.json)

| BS | Batch Manifest（含3个repeat） | 每repeat独立Batch | Decode Forward（含终点） | Routed raw行 | 完整零负载聚合行 |
|---:|---|---:|---:|---:|---:|
| 1 | [bs-001](../../experiments/router_trace_workload_v1/frozen/batches/bs-001.json) | 256 | 32768 | 3145728 | 47185920 |
| 4 | [bs-004](../../experiments/router_trace_workload_v1/frozen/batches/bs-004.json) | 64 | 8192 | 3145728 | 11796480 |
| 8 | [bs-008](../../experiments/router_trace_workload_v1/frozen/batches/bs-008.json) | 32 | 4096 | 3145728 | 5898240 |
| 16 | [bs-016](../../experiments/router_trace_workload_v1/frozen/batches/bs-016.json) | 16 | 2048 | 3145728 | 2949120 |
| 32 | [bs-032](../../experiments/router_trace_workload_v1/frozen/batches/bs-032.json) | 8 | 1024 | 3145728 | 1474560 |
| 64 | [bs-064](../../experiments/router_trace_workload_v1/frozen/batches/bs-064.json) | 4 | 512 | 3145728 | 737280 |
| 合计 | 同一256 Prompt池 | 380 | 48640 | 18874368 | 70041600 |

每repeat另有3040个Prefill chunk forward；常规Decode48260次，终点380次。三次合计1140Batch、145920Decode Forward（144780正常+1140终点）、56623104 routed raw、210124800 aggregate。Shared另有三次14155776 raw和3502080 aggregate，绝不当第61个routed expert。

六组在4个cohort内按同一冻结次序切组；repeat0/1/2相同排列/分组/greedy seed，以三个独立进程运行，不将它们当新增独立样本。batch_uid包含repeat，Trace键还含experiment/mode，step每Batch从1开始。固定活跃是忽略EOS停止的受控实验，metadata明确标注；自然EOS独立运行、不补请求，active_B可下降。Prefill不录；128输出只需127正常Decode，额外一步观测y128路由、不生成y129。

来源替换与限制：WikiText2替代103以便紧凑复现；Wikinews替代授权不明确的CNN/DailyMail文章；MBPP包含四split及原测试字段以满足无重复文档的Token量。WikiText卡片CC-BY-SA版本表述差异保留并说明归属/share-alike；没有声称数据统一MIT或无条件再分发。

## 3. 数据规模与保存效率

[完整计数和codec报告](../../experiments/router_trace_workload_v1/reports/storage_estimate.json)。ZSTD/NPZ大小用偏斜和分散两类**合成分布**在真实schema上写盘编码并读回核验，属于估算场景，不是Qwen实测或压缩上下界：

| 类型 | 单repeat六组总量 | 三repeat总量 |
|---|---:|---:|
| Routed raw Parquet | 29.55–43.73 MB | 88.66–131.18 MB |
| Routed dense aggregate Parquet | 3.51–12.05 MB | 10.53–36.15 MB |
| 压缩NPZ（含身份/轴） | 1.23–9.61 MB | 3.68–28.82 MB |
| uint8 load净payload（未压缩、不含轴） | 70041600 B | 210124800 B |

MB为十进制；三repeat load净payload约200.39 MiB。表中压缩估算不含Shared/辅助/audit/源码/失败attempt，真实路由和weight熵会改变大小，Pilot必须重新按实测校准。运行输出暂留30GiB，独立备份额外30GiB。大表按批生成、ZSTD rowgroup65536，不按Token/Expert分别写文件；整batch CPU物化的内存/时间仍需实卡服务器测量。

## 4. 备份恢复结论

[最终恢复报告](../../experiments/router_trace_workload_v1/reports/backup_restore.json) · [最终演练日志](../../experiments/router_trace_workload_v1/logs/backup-restore-final.log) · [恢复后的Expert序列](../../experiments/router_trace_workload_v1/recovery-rehearsal-final/expert_replay.json)

本地完整/不完整Batch恢复通过。修复了旧回执在二次备份中被覆盖的问题；现在保留原receipt并新增编号receipt，记录的源文件hash仍有效。最终演练目录 `recovery-rehearsal-final/`；前两次目录保留历史证据。

**远端备份目标尚未配置，云端备份没有完成。** 销毁服务器前必须将结果/来源/环境/失败日志搬到不会随实例删除的独立存储，目标端逐文件hash、完整矩阵或partial状态、Parquet/NPZ重读和Expert序列恢复均通过。仅本机第二目录不足以允许销毁。

## 5. 尚未完成与真实Pilot检查清单

- [ ] Phase A：现场环境/完整checkpoint/BF16单卡加载，GPU型号、driver/CUDA、依赖/source/model hash记录。
- [ ] Phase B：BS1实际Dispatch witness、每Token4个不同专家、24层覆盖、Shared独立、raw/aggregate/NPZ完全一致。
- [ ] Phase C：Trace开关前后所有forward末Token logits和输出ID精确一致；不同进程重复核查。
- [ ] Phase D：BS4→8→16→32逐级完整context，分开记录Prefill/Decode/写盘/采集开销和显存。
- [ ] Phase E：BS64同时64活跃、2048prompt/BF16、末Token logits API、高效SDPA/chunk/cache正确，≥10%显存余量；CPU峰值/物化也检查。
- [ ] Phase F：每B1个预热pair+3测量pair开关开销，正常batch写盘/聚合耗时；driver采样峰值与allocator峰值分开。
- [ ] Phase G：按实测分BS耗时估算三次矩阵GPU小时、加载/验证/外传/计费时间并确定续租。
- [ ] 真实自然EOS覆盖情况、chunk256与unchunked敏感性、实际batch远端备份恢复。没有EOS发生应标未覆盖。

所有GPU值当前为未测，不填写0或伪造性能。默认Pilot每B还运行8次开销诊断，初始2–3小时窗口不构成完成承诺。实际供应商、网络、单价、远端目标和操作预算仍由现场配置；不属于需要重新开发的输入/结构问题。

## 6. 第一条执行命令和通过/失败/停止标准

先按 [执行手册](router_trace_execution_runbook.md) 搬包并安装独立cu121环境。在云机包根、环境就绪后第一条Pilot检查命令：

```bash
CUDA_VISIBLE_DEVICES=0 /opt/router-trace-venv/bin/python -m benchmarks.router_trace.cli check-env --require-cuda --out /data/pilot-env-001.json
```

完整checkpoint现场准备后：

```bash
bash experiments/router_trace_workload_v1/scripts/run_pilot.sh /opt/router-trace-venv/bin/python /data/models/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 /data/router-pilot-001
```

**成功：** 自动smoke等价、六级容量/路由/产物检查全部通过，pilot_summary具备实际峰值和耗时，人工补充检查/预算与独立备份验收完成。只有此时评估正式矩阵准入。脚本不会自动执行正式实验。

**失败：** hash/版本/层/路由异常、输出不等、OOM、显存余量不足、文件损坏任一发生即失败。保存错误/已有COMMITTED；BS64失败不能静默改精度、长度、模型或BS，先复现定位再版本化修复。

**停止：** 首小时小B仍不通过、达到租期预算、无法保证独立备份、出现不可解释路由分叉时停止扩展。保留有效及失败证据；未核验独立备份不得销毁唯一数据盘。

## 7. 本轮改动范围和验证入口

修改 `benchmarks/router_trace/{artifacts.py,decode.py,cli.py,pilot.py,server.py,README.md,VALIDATION.md}`，新增 `tests/test_readiness.py`；用途分别为兼容uint8、阶段计时、repeat/实验语义/失败记录、开销配对、回执保留及验收。工作负载目录新增真实源/Tokenizer快照、14份冻结产物、重建/估算/恢复/Pilot启动/校验脚本、日志报告及工具分发包。五份原规划文档已更新，本报告新增；根README原改动保留。

实际执行：`python -m unittest discover -s benchmarks/router_trace/tests -v`；`build_workload.py` 两次；`estimate_storage.py`；`rehearse_recovery.py` 完整/partial；`pip check`；源码包解包/离线校验；六组全计划dry-run；受保护子仓库前后status/diff一致性检查。结果证据统一保存在工作负载 `reports/` 和 `logs/`，测试 [日志](../../experiments/router_trace_workload_v1/logs/tests-task03-final.log)。未重建或清理任何硬件仿真环境。

补充最终证据：[三进程计划/脚本/文件链接检查](../../experiments/router_trace_workload_v1/reports/final_checks.json)、[受保护仓库状态](../../experiments/router_trace_workload_v1/reports/protected_repositories.json)、[解包后30项测试](../../experiments/router_trace_workload_v1/logs/unpacked-tests-final.log)。解包测试在独立源码目录、复用本地锁定CPU虚拟环境运行，不声称重新安装了一个全新环境。首次解包测试从错误的工作目录启动导致导入失败，原日志保留；切到包根按文档命令重跑全部通过，未改代码绕过失败。

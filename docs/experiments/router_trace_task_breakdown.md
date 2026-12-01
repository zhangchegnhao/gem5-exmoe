# Router Trace 任务拆解与当前准入清单

Task 03 更新，2026-11-30。沿用Task01模型规格与Task02实现，本轮没有重开发采集器或硬件模型。

| 工作项 | 当前状态 | 证据 |
|---|---|---|
| 固定模型/Transformers配置与源码、依赖锁 | CPU通过；CUDA待实卡 | benchmarks/router_trace/provenance、requirements*.lock、VALIDATION.md |
| 实际Dispatch采集、Decode、聚合/validator/replay | CPU通过；真实checkpoint待Pilot | 30项本地测试，旧25项保留加5项增量 |
| Mixed四域比例 | 用户已确认各25% | mixed-open-v1配置，64×4 |
| 数据源/Tokenizer/Prompt | 冻结，256×2048，无padding/special IDs | workload frozen/dataset_config、prompt_manifest、integrity_report |
| 六BS Batch分组 | 冻结 | frozen/batches六份JSON，每repeat380batch |
| repeat与EOS语义 | 冻结 | 三个独立进程、同排列；fixed受控忽略EOS，natural独立 |
| uint8保存与规模 | 已验证无损；压缩估算已测synthetic | tests/test_readiness.py、reports/storage_estimate.json |
| 中断恢复/备份 | 本地独立目录通过 | reports/backup_restore.json；二次回执覆盖问题已修复并测试 |
| Pilot启动与开销记录 | 接口/脚本CPU和语法验收；GPU未运行 | run_pilot.sh、summarize_pilot.py、执行手册 |
| 正式远端备份 | 待配置/云端恢复待验 | 不声称已完成上传或云端备份 |
| 真实A100 Phase A–G | 全部待执行 | 实卡正确性/兼容性/显存/时间和租期待测 |
| 全矩阵三repeat/统计 | 未执行 | 1140batch的计划已准备，不是采集结果 |

## G0：短时Pilot的本地准入

- [x] 固定Tokenizer/source revision、许可记录、256条真实Prompt及六组清单。
- [x] 所有有效Token长度2048、逐span重建/hash、相同Prompt池、独立第二次离线重建。
- [x] CPU Dispatch/零负载/Prefill/Decode/EOS/Padding/终点/恢复测试通过。
- [x] uint8不溢出、旧uint32兼容、Parquet/NPZ逐元素一致、Expert序列回放。
- [x] 独立目录备份恢复及不完整batch新attempt重跑通过。
- [x] 配置参数/manifest/输出/日志/失败保留/validate/dry-run命令齐全。
- [ ] 由用户现场选择完整独占A10080GB、网络/单价、初始租期预算和远端备份目标。

**本地工程准入已满足，可租短时A100进行Pilot。** 这不授权当前租赁或正式实验；供应商与备份地址是部署选择，不能假定已配置。远端恢复是销毁云机前硬门槛。

## G1：正式矩阵的GPU准入

- [ ] 环境/模型实际revision、24层、60 routed/Top4/shared1、BF16/cu121/单卡SDPA。
- [ ] BS1真实dispatch witness与全部路由对应、采集开关logits/Token精确相同。
- [ ] 逐级BS4/8/16/32/64完成128输出/终点协议，无OOM且显存≥10%余量。
- [ ] Prefill末logits生效，chunk/cache/mask正确，naturalEOS真实覆盖情况明确。
- [ ] Phase F开销/每batch写盘/CPU与GPU内存记录，Phase G实测小时及预算可接受。
- [ ] 相同输入独立进程重复检查，实际batch远端备份与恢复校验。

任何一项失败停止扩展，保存错误。BS64不通过不得静默改精度/长度/模型/BS。下一步只执行真实Pilot，不开发MTS/WFA、能耗模型、预测器或修改gem5/AttAcc/Ramulator2/TokenStack。

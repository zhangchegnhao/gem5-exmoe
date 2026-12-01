# Task04 A100 Router Trace Pilot

本目录保存 2026-11-30 真实 Qwen Pilot 的配置、执行脚本、日志和备份验收。最终结论见 `../../docs/experiments/a100_pilot_validation_report.md`，不能把准备日志或中途通过状态当最终准入。

- 固定模型：Qwen/Qwen1.5-MoE-A2.7B，revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`。
- 输入：Task03 冻结的 Mixed 256×2048，同一 Tokenizer；四域各 25%。
- 云端：`/data/router-task04/workspace`，独立环境 `/opt/router-trace-venv`。
- 只运行每级单 Batch Pilot、等价诊断、开销配对；没有授权启动 1,140 Batch 正式矩阵。
- 用户确认本地 `backup/` 为持久化目标，`restored/` 为独立恢复目录。实例和源数据不自动删除。

## 执行记录与边界

默认 allocator 的 BS16 全长运行完成 forward 后因 reserved 峰值不足10%余量被门禁拒绝。失败 attempt 保留，未提交为有效 Trace。随后显式采用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，独立输出 `results/allocator-expandable-v1/`，模型、BF16、2048输入、128输出、chunk256及SDPA协议不变。

兼容性首个 BS16 short 已启动时仍使用原 experiment_id，其独立路径和 `launch-environment.json` 明确区分环境；之后配置使用 `-alloc-exp-v1` 后缀。不得只靠 experiment_id 拼接不同路径中的数据。最终容量和开销统计只采用同一 allocator 变体。

```bash
# 云端工作区：单项Pilot示例；已有目录会拒绝覆盖。
/opt/router-trace-venv/bin/python experiments/router_trace_pilot_task04/scripts/run_one.py short 1 --allocator-expandable
/opt/router-trace-venv/bin/python experiments/router_trace_pilot_task04/scripts/run_one.py capacity 1 --allocator-expandable
```

`run_levels.sh` 保存最初默认环境执行顺序；`run_remaining_levels.sh` 保存兼容性复测后的高Batch顺序；`run_final_diagnostics.sh` 为最终环境小Batch复核、EOS/Padding、Prefill敏感性和两个代表BS的开销配对。所有均为显式人工入口，失败即停，不运行正式矩阵。

## 证据说明

- `protected-before.json` / `protected-after.json`：硬件子仓库 status/diff 逐字节对照。
- `toolkit-before.json` / `changes-task04.json`：本轮 Router Trace 文件变化。
- `model-provenance-crosscheck.json`：官方revision元数据与镜像文件hash对应。
- `backup/`：回传云端结果、源码/输入、环境、执行和失败日志；完整权重和wheel缓存不回传，其来源/hash保留。
- `restored/`：从归档独立解包，逐文件Hash、Parquet/NPZ、实际checkpoint Trace、Expert回放重新验收。
- `scripts/verify_export.py`：读取恢复树并验证；输出报告必须在被校验树外。

时间为同步阶段墙钟，包含Python dispatch和采样；不是纯GPU kernel时间或能耗测量。终点Probe单独记录和计时。强制EOS/Padding诊断独立标记，不能当自然Serving性能样本。

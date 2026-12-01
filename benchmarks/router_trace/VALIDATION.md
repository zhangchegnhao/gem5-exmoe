# Task 02 本地验证记录

本地开发环境为独立 `.venvs/router-trace`，Python3.10.12、torch2.5.1+cpu、Transformers4.46.3、NumPy1.26.4、PyArrow18.1.0；其他版本见 `requirements.lock`。未修改系统Python、`.venvs/attacc`或旧A100工具环境。仅安装CPU开发依赖，未下载Qwen权重。

## 测试范围

`tests/test_pipeline.py`包含25项测试：

- 原始/实例适配forward的FP32和BF16 logits精确相等、权重不变、方法恢复；开启Decode记录时全程logits/生成Token精确相等。
- BS1/BS4、多step、8 routed experts/Top4、Shared实际输入独立处理、零负载完整性；上游可选norm_topk_prob行为保留。
- Prefill分块尾部q_len=1仍不进入Trace；last-token-logits与完整logits末位置一致；分块Prefill与不分块小模型数值对比。
- 128输出对应127标准forward或128含终点probe；probe没有下一输出；输出budget1的0/1forward边界。
- 自然EOS在Prefill/中途/输出上限处结束；全batch提前结束时空Parquet及空tensor合法；KV压缩后logits与逐请求执行相符。
- pad=eos时固定模式EOS仍为有效输入；左padding有效position正确；真实checkpoint的generation_config padding回退且不修改模型config。
- 物理MoE层非连续映射；24层×60专家的小hidden随机模型验证全层覆盖（不是14.3B checkpoint）。
- 2048prompt/128输出的小模型全流程；BS64×2048prompt的小模型last-token-logits形状检查（Decode2输出，不代表真实BS64显存压力测试）。
- raw→zero-preserving aggregate→Parquet→NPZ→单Expert时间序列一致；重复运行路由/count一致。
- 17种语义损坏反例、文件截断、缺层/零行、跨batch/repeat、Shared混入、非法权重、EOS/probe错误均拒绝。
- hash/version guard、buffer溢出拒绝；实际故障注入后保留已提交batch、失败attempt不变、新attempt恢复；重复恢复不重跑；备份目标读回校验；已有输出拒绝覆盖。
- 本地四域语料打包可重复、不靠padding补长；六组划分逻辑使用同一输入集合，不拼接batch时间序列。

运行命令：

```bash
HF_HOME=/tmp/router-trace-hf PYTHONDONTWRITEBYTECODE=1 \
  .venvs/router-trace/bin/python -m unittest discover -s benchmarks/router_trace/tests -v
.venvs/router-trace/bin/python -m pip check
```

运行原始日志和示例放在 `experiments/router_trace_local_20261130/`；最终结果以其中的 `logs/tests-final.log` 和run目录中的 `validation/report.json` 为准，不用文档代替日志。开发中曾发现并修复Parquet list child名回读差异、JSON整数键导致恢复误判，两次失败日志保留在本地，不当成功数据。

## 实现偏差与边界

- 使用固定源码的两处observer插入及实例绑定；没有修改安装目录或复制重写数值算法。完整上游文件hash不一致直接拒绝。
- buffer按batch有界，最终批量GPU→CPU后同步写Parquet，没有实现异步writer；Shared仅记录执行行数、不记录sigmoid权重。两者在manifest/README中声明。
- audit有实际where/Expert输入witness；正常正式配置关闭audit，只保留actual topk tap和Shared输入观察。FFN空调用不增加负载。
- 环境检查验证锁定共同依赖、torch/Transformers版本；CUDA overlay仅核验官方wheel依赖元数据，不宣称本地安装或运行了CUDA包。
- 所有真实模型加载调用 `local_files_only=True`；CLI没有自动权重下载入口。模型snapshot自身由用户提供，实际文件hash记录用于复现；仅声称本地检查一致，不伪称本轮取得真实权重来源证明。
- 输入准备支持有revision/license的本地四域JSONL；没有下载或采样真实Mixed数据集，未取得正式Tokenizer文件。这是租赁前剩余工作。
- 不导出科学统计图，不做能耗/在线调度/硬件扩展；这次交付是可执行采集闭环和负载回放。
- GPU计时目前为包含同步/采集的墙钟和PyTorch显存峰值，不等于无Trace模型TPOT；driver free只在batch末检查。Pilot需补充连续driver显存观测和tap开销对照。

## A100准入结论

CPU软件闭环、边界/反例验证、恢复/备份工具已具备。**完整租赁准入尚未全部满足**：先准备真实Mixed2048token清单、固定Tokenizer及可复现语料来源，确认备份目标；然后才能开始短时A10080GB Pilot。

真实checkpoint加载、CUDA依赖兼容、高效SDPA/chunk mask数值一致、tap开启前后真实模型等价、B64全上下文显存余量、性能/写盘开销都必须在Pilot验证。Mock通过不代表这些项目通过，也不允许直接宣布正式六组BF16矩阵已准备完毕。

## Task 03 本地增量验收（2026-11-30）

保留以上 Task 02 的历史 25 项结果。增量测试覆盖 uint8 与旧 uint32 的逐元素/轴一致、BS64 最大单专家64与总量256、溢出拒绝、CPU trace 开关计时配对、独立进程 repeat 筛选计划。
本轮最终测试日志在 `experiments/router_trace_workload_v1/logs/tests-task03-final.log`；实际通过数量由日志与准入报告记录。
实际输入两次离线重建逐字节相同，报告在 `experiments/router_trace_workload_v1/reports/reproduction.json`。
Mock 完整备份/独立恢复/不完整 batch 新 attempt 重跑的持久证据在同目录 `reports/backup_restore.json`。
这些 CPU 检查不能代替真实 checkpoint 的 Dispatch Hook、BF16 等价、CUDA/SDPA 或 BS64 显存验收；尚未执行任何 A100 Pilot。

## Task 04 Pilot 增量（真实结果另见Pilot报告）

新增未修改upstream forward的Python局部变量诊断，直接观察实际TopK/执行weight和where dispatch，不重算Router。与Adapter开启侧逐项精确比较raw、shared、witness、Expert输入张量/行数、MoE输出、末logits/生成ID，容差atol=rtol=0；仅用于正确性，不用于性能数据。
`forward_types`在batch manifest逐forward保存prefill/normal_decode/terminal_probe；计时分离正常Decode与Probe，阶段峰值与KV字节独立保存。CLI replay默认排除terminal probe，可显式`--include-terminal-probe`；Python回放函数为兼容旧调用默认仍包含probe，新在线调用必须显式False。
CPU新增3项验证：严格引用侧对比、观测权重篡改拒绝、127正常+1终点/计时/回放过滤；共33项。日志在 experiments/router_trace_pilot_task04/logs/，真实GPU测试结论以 a100_pilot_validation_report.md 为准。

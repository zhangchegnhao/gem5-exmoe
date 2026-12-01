# Mixed Open v1：冻结输入与 A100 Pilot 包

2026-11-30，用户确认百科、新闻、数学题解、代码各25%。已实际生成 **256条，每域64条，每条2048个有效Qwen Token**。这是基于真实语料的打包续写工作负载，不是256条原样用户提问，也不是在线Serving请求分布或任务准确率基准。

主要产物：

- `frozen/prompt_manifest.json`：全部input_ids、attention_mask、prompt_id、token_length、token_sha256、来源分段/原始记录ID/offset/revision/attribution。
- `frozen/dataset_config.json`：来源commit/文件URL/hash、用户确认比例、seed=20261130、全部处理规则。
- `frozen/selected_documents.jsonl`：所有被选原始文档内容及来源、许可、归属，供逐span重建。
- `frozen/integrity_report.json`：256个不同ID/内容hash，全长2048，524288有效Token，padding=0，special IDs=0，逐span重建与分组覆盖通过。
- `frozen/batches/bs-{001,004,008,016,032,064}.json`：六份实际清单，各含repeat0/1/2。每repeat batch数256/64/32/16/8/4，总380；三次1140。
- `reports/reproduction.json`：独立第二次离线构建全部14个输出字节一致；`reports/storage_estimate.json`：计数和压缩实测估算；`reports/backup_restore.json`：本地恢复证据。
- `SHA256SUMS.json`：输入、源数据、Tokenizer、构建/启动工具的文件完整性；`scripts/verify_bundle.py`：离线核验。

## 来源与版权记录

| 域 | 固定仓库 / revision | 范围与许可 |
|---|---|---|
| 百科 | Salesforce/wikitext @ b08601e04326c79dfdd32d625aee71d232d685c3 | wikitext-2-raw-v1/train；卡片头CC-BY-SA-3.0/GFDL，正文另称CC-BY-SA-4.0；原卡片保留 |
| 新闻 | izumi-lab/wikinews-en-20230728 @ 682cb1079b7b726cdb337275b2343043d10f9fd6 | train，CC-BY-2.5；每文保留Wikinews URL |
| 数学 | openai/gsm8k @ 740312add88f781978c0658806c59bc2815b9866 | main/train，MIT；问题与原答案 |
| 代码 | google-research-datasets/mbpp @ 4bb6404fdc6cacfda99d4ac4205087b89d32030c | full的train/test/validation/prompt全部四split，CC-BY-4.0；题目、代码、setup、tests、challenge tests |

以上开放许可允许遵守其条件的研究使用。许可证卡片、API快照和原始Parquet存于 `sources/`，具体固定下载链接和SHA256在数据配置中。百科逐篇归属链接、新闻原始URL、数学行号、代码task_id及文件行号均在selected_documents及Prompt span内。
保留原作者/数据集/Wikipedia/Wikinews归属及原文链接；派生数据分享时保留许可、变更说明及适用的share-alike条件。许可证链接：[CC-BY-SA-3.0](https://creativecommons.org/licenses/by-sa/3.0/)、[CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/)、[GFDL](https://www.gnu.org/licenses/fdl-1.3.html)、[CC-BY-2.5](https://creativecommons.org/licenses/by/2.5/)、[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)、[GSM8K MIT](https://github.com/openai/grade-school-math/blob/master/LICENSE)。不将整个Mixed重新声明为单一MIT许可。WikiText卡片版本表述不一致已明确记录；不宣称已核对每篇文章的全部历史授权。研究复现保留原许可和归属，若公开再分发修改文本需按各来源条款处理。

对Task01候选的有记录调整：采用紧凑可重建的WikiText2替代WikiText103；新闻选择有明确文章开放许可的Wikinews，CNN/DailyMail仓库标签不足以证明新闻文章文本允许再分发，未选用；MBPP train的题目+代码不足131072 token，故使用原始全部split和测试字段，未重复文档以凑长度。MBPP这里只衡量路由负载，不做训练/测试准确率比较。`sources/` 内其他候选API仅是审查证据，不属于Mixed组成。

## Tokenizer与打包协议

Qwen/Qwen1.5-MoE-A2.7B revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`，Transformers4.46.3/tokenizers0.20.3，Tokenizer文件字节hash锁定。仅下载Tokenizer、config、generation_config和LICENSE，**无完整模型权重**。

同域按稳定记录ID排序后Python Random(20261130)洗牌，换行归一化，逐文 `add_special_tokens=False` 编码，以独立编码的双换行token271分隔；每域token stream依次截取64段不重叠2048 Token，尾部丢弃。没有padding、chat template、自动BOS/EOS。Token流拼接是精确定义，不假定拼接文本再次tokenize一定相同。保存input_ids是最终模型输入；各span重新从原文编码可完全重建。Prompt可能横跨多篇文档或截于文档内部；后续统计按来源父文档聚类，不能假定相邻片段独立。

4个cohort各64条，每域16条；cohort内部固定洗牌，六个BS都按相同顺序连续切组，不跨cohort。BS64有4个独立batch，时间序列绝不接起来。`batch_id`在repeat内唯一，`batch_uid=repeat-N/batch_id`跨repeat唯一；Trace完整键含experiment/repeat/mode/batch。
三次repeat通过三个独立进程执行，Prompt排列/分组/greedy seed相同，用于确定性重现和运行时间波动；不是三个独立统计样本。改变排列或采样需另建版本，不在本版本中暗改。固定活跃模式忽略EOS停止并标注after_eos，是受控工作负载；自然EOS不补充新请求，活跃数下降，独立mode/目录分析。

## 本地复现与云上入口

从仓库根运行（新输出目录，拒绝覆盖）：

```bash
.venvs/router-trace/bin/python experiments/router_trace_workload_v1/scripts/verify_bundle.py
HF_HOME=/tmp/router-trace-hf PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python experiments/router_trace_workload_v1/scripts/build_workload.py --out /tmp/mixed-rebuild-new
HF_HOME=/tmp/router-trace-hf PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python -m unittest discover -s benchmarks/router_trace/tests -v
```

原始小数据源和Tokenizer已在包内，可离线重建，不需要下载整个数据集。需要重新获取源Parquet时用dataset_config每文件的固定URL及hash核验，Tokenizer按上方固定模型revision，不能使用main。分发时携带 `benchmarks/router_trace`、`benchmarks/a100/{common.py,collect_env.py}` 和本目录；现有 `package.py` 负责代码，本目录需一同复制。不要只拷贝Prompt而丢弃来源/许可。

云机先安装独立cu121环境并准备固定checkpoint，然后明确调用 `scripts/run_pilot.sh PYTHON MODEL_DIR NEW_OUT`；它在首项失败时停止，不会启动正式矩阵。完整三repeat另用 `scripts/run_full.sh`，只能在Pilot人工验收后运行。详细Phase A–G、恢复及销毁检查见 [执行手册](../../docs/experiments/router_trace_execution_runbook.md)。当前只允许短时Pilot准入，真实GPU结果全部待测。

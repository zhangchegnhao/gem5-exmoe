# Qwen MoE hardware specification audit

本实验独立检查官方 `Qwen/Qwen1.5-MoE-A2.7B`，不修改 gem5、AttAcc、旧路由实验或全局依赖。
固定模型 revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`；固定 Transformers 4.46.3。
这是功能/数据布局规格提取，没有新增硬件时序模型。

## 输出

正式结果目录 `results/final-v3/`。证据模式为 Range，不表示完整权重载荷下载。
`results/full-v1/` 是初次成功提取，保留作历史；v2 增加官方 metadata Git blob 校验并修正文案，v3修正JSON中源码相对路径，以v3为准。

- `qwen_moe_hardware_spec.md`：综合报告。
- `ce_dp_pim_compatibility.md`：分片、算子覆盖、精度与资源约束。
- `expert_architecture.json`：24 层逐层结构及权重独立性。
- `expert_ffn_structure.json`：真实 forward 公式及源码位置。
- `expert_matrix_shapes.json`：所有实际 Tensor 与全部专家条目。
- `expert_precision_report.json`：权重存储 dtype、实际 CPU 探针与未知累加精度。
- `expert_storage_report.json`：逐层/全局参数和字节统计。
- `provenance.json`、8 个 `*.header.json`、`runtime_probe.json`、`artifact_hashes.json`：验证证据。

`sources/` 保存官方 config/index/model API/LFS hashes/模型许可及原始源码；
`weights/` 保留本次已中止完整下载的片段；不将它们当作完整 checkpoint。后续完整下载成功才会出现标准八分片。
`sources/ranges/` 保存八个真实文件头与14个完整矩阵载荷，本次实际验证使用这些文件。
`scripts/` 和 `tests/` 保存复现脚本与测试；`logs/` 保存实际日志。
本次文件头与抽样载荷直接取自官方固定 revision。每次 HTTP 206 的 Content-Range 和总文件大小均检查。
完整分片 SHA256 仅记录官方预期值，本次**没有完成全文件 SHA256 校验**。独立完整下载模式才要求与该值相同。

## 从本工作区复现

在 `/home/ubuntu22/gem5` 运行。已有 `.venvs/router-trace` 含
PyTorch 2.5.1+cpu、Transformers 4.46.3、Safetensors 0.4.5；本任务未升级它们。
提取器使用 meta 模型检查全模型参数结构；实际计算只载入选定专家及一层 MoE，避免常驻完整模型。
建议至少 8 GiB 可用 RAM；Range 证据约 116 MiB，完整下载模式约 60 GiB 磁盘（含可选分段副本）。

```bash
# 本次使用的网络步骤（sources中的config/index/API和源码已随本实验提供）。
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch_ranges.py

# 可选完整下载：从固定官方 revision 下载并验证约28.6GB。
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch.py

# 可选替代的大文件传输（先用 fetch.py 取得 sources 中的小文件）。
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch_chunks.py --host https://huggingface.co --workers 64

# 离线测试：损坏文件、索引差异、漏专家、分片覆盖。
python3 -m unittest discover -s experiments/qwen_moe_hardware_spec_20261201/tests -v

# 离线完整提取 + 实际权重 smoke test；每次必须使用新的输出目录。
HF_HOME=/tmp/qwen-hardware-hf .venvs/router-trace/bin/python experiments/qwen_moe_hardware_spec_20261201/scripts/extract.py --range-evidence --output experiments/qwen_moe_hardware_spec_20261201/results/reproduce-v1

# 独立验收（包括报告文件 SHA256）。
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/validate_results.py experiments/qwen_moe_hardware_spec_20261201/results/reproduce-v1
```

已有正式输出不可覆盖；再次复现请换目录名。Range 模式核验已下载文件头及抽样载荷的 SHA256，
实际构建 BF16 Tensor 运行 probe。完整文件全部下载后，去掉 `--range-evidence` 可以额外重新计算每片 SHA256，
并用 Safetensors/PyTorch 实际读取每张 tensor，不能用旧 download manifest 代替验证。
固定源码必须与实际安装的 modeling/configuration 模块逐字节一致，否则提取失败。

另一环境需自行建立隔离环境安装上述版本。CPU/GPU 版 PyTorch 差异必须记录；
本报告未提供 wheel 镜像，重建环境需要包源可用。安装命令示例：

```bash
python3 -m venv /tmp/qwen-spec-venv
/tmp/qwen-spec-venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
/tmp/qwen-spec-venv/bin/pip install transformers==4.46.3 safetensors==0.4.5 numpy==1.26.4
```

## 验证口径与限制

- 全量形状和 dtype 从真实权重序列化 Tensor descriptor 读取；14张完整载荷额外构建实际 Tensor 验证。配置仅用于交叉检查。Top-K 不存在于权重中，使用配置与实际源码属性。
- 单 Expert 三个投影无 bias；完整 MoE 还有 Router、Shared gate、Softmax、Top-K、加权聚合。
- 本次记录每 shard 官方预期 SHA256但未做全文件比对；头部/抽样 tensor SHA256、offset 和 meta Parameter identity 分别记录证据内容、存储独立性与源码参数独立性。未检查所有矩阵数值是否相同。
- probe 输入是固定随机种子的 synthetic activation，权重为真实 checkpoint；不能冒充语言模型实际 hidden state 分布。
- CPU BF16 和 FP32 的 16 个 FFN case、Router/Shared gate case 验证公式与可见 dtype；未执行完整 MoE 聚合。
  不证明 GPU kernel 内部累加精度或全部设备上的 bitwise 一致性。
- 硬件 BF16×BF16/FP32 accumulation 来自用户给定设计，不是 tensor 文件可测量属性。
- 无 CE-DP-PIM RTL/指令集/互联与阵列参数，兼容性结论是条件性的，不报告性能收益。
- 存储均区分 bytes、MiB/GiB（2 的幂）和 GB（10 的幂）；不含 KV、ECC、padding、复制与 scratch。

## 工作区检查

父仓库初始分支 `main`，commit `580be57ba65b8d0541719782500762a2ef49ae97`。
已有 `README.md` 修改，以及 `benchmarks/`、`docs/experiments/` 和多份路由实验未跟踪文件，均保留。
gem5 子仓库 v24.1.0.3，commit 短号 b9da2bf，检查时 clean，已有可执行文件
`gem5-src/build/X86/gem5.opt`。本任务不调用构建、不切换分支、不更改现有环境。

实际执行命令与最终测试结果见 `logs/commands.md`、`logs/unit_tests.log`、`logs/extraction_final.log` 与 `logs/acceptance_final.json`。

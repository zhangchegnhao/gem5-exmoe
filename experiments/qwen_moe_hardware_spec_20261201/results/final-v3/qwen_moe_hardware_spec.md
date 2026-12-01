# Qwen1.5-MoE-A2.7B 专家与硬件规格

## 目标与证据边界

本次检查固定官方模型 [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/tree/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9)，
revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`，实现固定 Transformers **4.46.3**。配置中的 `4.39.0.dev0` 是保存时标记，
不是本次运行版本。本目录的 `provenance.json` 保存来源文件 SHA256、每个 shard 的官方预期 LFS SHA256（未全文件验证）和源码行号。
模型不通过自定义 remote code 实现，本次验证的是该固定 Transformers 原生 Qwen2MoE 实现。

通过 HTTP Range 读取完整八个实际 Safetensors 文件的序列化张量目录，逐一提取全部 4659 个 Tensor 的 shape、dtype、
元素数和数据区间；行主序布局来自 Safetensors 格式契约。**全文件 SHA256 未验证**，不能宣称已检查全部数值载荷。
另外下载 14 个完整真实 Tensor 载荷（12 个专家矩阵及 Router/Shared gate），记录实际下载 bytes 的 SHA256，
用于 CPU 实例化和 forward 测试。完整下载脚本保留，可选全文件模式能追加官方 LFS SHA256 复核。检查全部 24 层、1440 个 Routed Expert、24 个 Shared Expert，
共 4392 张专家投影矩阵。全模型 meta 构造的 state_dict 与权重逐键逐形状匹配。
形状依据实际权重文件头；专家结构覆盖全量，数值计算使用抽样载荷。所有详细条目见 `expert_matrix_shapes.json`。

## 结构

| 项目 | 结果 | 依据 |
|---|---|---|
| Transformer/MoE 层 | 24/24 | 全权重层编号与源代码模块实例 |
| 每层 Routed Expert | 60 | 每层实际专家键与 ModuleList |
| Top-K | 4 | config + 实际模块属性 + forward topk；权重本身不编码 K |
| 每层 Shared Expert | 1，始终计算 | 实际权重 + forward |
| 隐藏维度 D | 2048 | 三个实际投影交叉验证 |
| Routed 中间维度 H | 1408 | 实际 Gate/Up/Down |
| Shared 中间维度 Hs | 5632 | 实际 Shared 三投影 |
| 一致性 | 24 层相同，且无 dense-only 层 | 全量遍历与源码构造 |
| 独立性 | 参数对象与文件存储独立 | meta 对象身份与非重叠 offsets；内容 SHA256 仅覆盖抽样矩阵 |

跨层参数在源码和序列化存储上独立；未对所有矩阵数值作内容相等性检查，不能证明所有内容均不同。
Shared 指“同层所有 token 共用”，不表示跨层共享参数。

## FFN 与完整 MoE 公式

行向量批 X[B_e,D]：

`F_e(X) = (SiLU(X @ Wg_e.T) ⊙ (X @ Wu_e.T)) @ Wd_e.T`。

因此单专家满足用户指定的 `Down(SiLU(Gate(X)) * Up(X))`。
三个 Linear 均无 Bias，内部无额外 norm、缩放或 dropout。源码依据为
[Qwen2MoeMLP](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L293)。

完整 MoE 的 `p=softmax_FP32(X @ Wr.T)`，取 Top4，**不作 Top-K 重归一化**，再把选中概率转为输入 dtype。

`M(X) = Σ_(e∈Top4) p_e F_e(X) + sigmoid(X @ Ws_gate.T) F_shared(X)`。

Shared 独立门控权重 [1,2048]；Router 权重 [60,2048]，均无 Bias。
参考 [Qwen2MoeSparseMoeBlock](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L656)。
MoE 输入来自 post-attention RMSNorm，输出在 expert 外加 residual。RMSNorm、路由加权、Shared sigmoid 不能从整层成本中遗漏。

## 矩阵与载荷（直接 dtype/shape；参数和 bytes 为推导）

| 类型 | 投影 | shape [out,in] | Tensor dtype | 参数 | bytes |
|---|---|---|---|---:|---:|
| Routed | Gate | [1408,2048] | BF16 | 2,883,584 | 5,767,168 |
| Routed | Up | [1408,2048] | BF16 | 2,883,584 | 5,767,168 |
| Routed | Down | [2048,1408] | BF16 | 2,883,584 | 5,767,168 |
| Shared | Gate | [5632,2048] | BF16 | 11,534,336 | 23,068,672 |
| Shared | Up | [5632,2048] | BF16 | 11,534,336 | 23,068,672 |
| Shared | Down | [2048,5632] | BF16 | 11,534,336 | 23,068,672 |
| Router | Linear | [60,2048] | BF16 | 122,880 | 245,760 |
| Shared gate | Linear | [1,2048] | BF16 | 2,048 | 4,096 |

三矩阵各自独立存储、连续行主序，没有 Gate/Up 融合、专家分组打包、量化 scale/zero-point。
逻辑转置只在 Linear 计算 `X W.T` 中体现；后端临时布局不由 checkpoint 决定。
单 Routed Expert：**17,301,504 bytes = 16.5 MiB**，
8,650,752 参数。
单 Shared Expert：**69,206,016 bytes = 66.0 MiB**，
34,603,008 参数。

每层 Routed 60 个共 1,038,090,240 bytes；加 Shared 后为
**1,107,296,256 bytes = 1056.0 MiB**。
再加 Router 与 Shared gate 为 1,107,546,112 bytes。

| 全模型分类 | 参数量 | bytes | GiB |
|---|---:|---:|---:|
| non_moe | 1,025,230,848 | 2,050,461,696 | 1.909641266 |
| routed_experts | 12,457,082,880 | 24,914,165,760 | 23.203125000 |
| routers | 2,949,120 | 5,898,240 | 0.005493164 |
| shared_experts | 830,472,192 | 1,660,944,384 | 1.546875000 |
| shared_gates | 49,152 | 98,304 | 0.000091553 |
| 全模型 | 14,315,784,192 | 28,631,568,384 | 26.665225983 |

全部专家（Routed + Shared）合计 **26,575,110,144 bytes = 24.75 GiB**。
全部模型参数载荷约 28.631568 GB；模型名 A2.7B 不代表常驻总参数量。
文件头和索引不计入上述参数载荷；完整 shard 文件合计 28,632,144,944 bytes。
这些不是单 Stack/单 GPU 容量：尚未决定分布、复制、ECC、对齐、KV 和缓存开销。

每 token 每层选中 Top4 + Shared 的 FFN 逻辑权重载荷为
138,412,032 bytes = 132.0 MiB；
FFN MAC 数为 69,206,016，不含门控、激活和组合。
按 1 MAC=2 FLOPs 时可再乘 2。它不是实测内存流量，也不是端到端吞吐；批处理可复用权重。

## 精度

全部 4659 个实际 checkpoint 序列化 tensor descriptor 均标记 BF16；其中 14 个完整载荷按该 dtype 解码为实际 `torch.bfloat16` Tensor。
CPU PyTorch 2.5.1+cpu、无 autocast、真实权重的 16 个独立 FFN probe 覆盖
Routed L0/E0、L12/E17、L23/E59 和 L0 Shared，B_e=1/3，BF16/FP32 两种计算模式；
另外用实际 Router/Shared gate/Shared Expert 运行 BF16 路径；未执行完整 L0 MoE 的 Routed 聚合。随机输入不是上游 Attention 实际激活。

| 项目 | 本次观察/结论 |
|---|---|
| Weight storage | 实际 BF16；显式 FP32 probe 将同一权重转 FP32 |
| Activation/MAC operand tensor | BF16 模式 BF16；显式 FP32 模式 FP32 |
| Gate/Up、SiLU、Hadamard、Down/output | probe 中随所选 BF16/FP32 模式 |
| Router logits | BF16 probe 为 BF16 |
| Router Softmax | 源码显式 FP32，probe 确认 |
| 选中概率 | FP32 Top-K 后 cast 回 BF16 |
| Shared sigmoid 与加权输出 | BF16 probe 为 BF16 |
| MoE combine 目标 buffer/output | 源码分配为 input dtype；本次未对完整聚合作 runtime probe |
| MAC 内部 accumulator | **未知/后端相关**，Python hook 不能证明；不能以 BF16 dtype 推断 |
| CE-DP-PIM FP32 accumulator | 用户提供的设计契约，尚未硬件验证 |

16 个 FFN probe 的源码 forward 与显式公式输出逐位一致、输出有限；Router/Shared probe 单独记录 dtype，见 `runtime_probe.json`。
未运行 CUDA kernel、完整 24 层推理或性能仿真。不同加载 dtype、autocast、融合内核和累加策略可能改变数值。

## CE-DP-PIM 与交付文件

核心 SwiGLU 适合 MAC-G/MAC-U 并行 Gate/Up，Down 使用双 MAC 的不同输出行，
Shared SFU 执行 SiLU/Sigmoid、Vector ALU 执行 Hadamard/概率缩放。
完整设计仍需确认 Shared 宽度、Z 重分布、路由与 scatter-add、BF16 舍入、共享带宽。
详见 [兼容性与分片公式](ce_dp_pim_compatibility.md)，不根据模块名称认定已实现算子。

机器可读文件：`expert_architecture.json`、`expert_ffn_structure.json`、`expert_matrix_shapes.json`、
`expert_precision_report.json`、`expert_storage_report.json`。证据附加文件包含全部 shard header、
`provenance.json`、`runtime_probe.json`、`artifact_hashes.json`。运行步骤和测试说明见实验根目录 `README.md`（../../README.md）。
直接值：权重序列化 shape/dtype/offset、模块属性、probe dtype；格式推导：连续行主序 stride；推导值：参数/字节聚合、MAC、分片和缓冲公式；
未知值：GPU 实际累加精度及 CE-DP-PIM 的未提供硬件参数。

本次证据模式为 `--range-evidence`。这是完整结构审查与数值载荷抽样，不等同于完整 checkpoint 的数值/文件完整性审查。

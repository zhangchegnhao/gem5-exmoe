"""Human-readable hardware interpretation of validated extraction results."""
from pathlib import Path


def write_reports(out: Path, architecture: dict, storage: dict, precision: dict, range_evidence=False) -> None:
    revision = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"
    compat = """# Qwen1.5-MoE-A2.7B → CE-DP-PIM v1.0 兼容性

本报告为**功能与数据布局级分析**，不是时序、周期、RTL 实现或性能测量。硬件输入仅为本任务给出的
Hybrid（BG Data Handler + PC Compute Engine）、Dual MAC、Gate/Up 并行、Down 双 MAC 池化、
BF16 Input + FP32 Accumulation、Shared SFU、Shared Vector ALU、GEMV/Skinny GEMM。
未获得可核验的 CE-DP-PIM 指令集、阵列尺寸、吞吐/延迟、PC/BG 数量或数据通路规格。
以下“需要支持”是实现约束，不能据模块名称认定功能已实现。

## 1. 三个 Projection 与实际形状

按行向量 X[B_e,2048]，权重按 [output,input] 存储：

| 路径 | Routed 权重 | Shared 权重 | 计算与资源 |
|---|---|---|---|
| Gate | [1408,2048] | [5632,2048] | MAC-G: X Wgᵀ |
| Up | [1408,2048] | [5632,2048] | MAC-U: X Wuᵀ，与 Gate 共享输入广播 |
| 非线性 | [B_e,1408] | [B,5632] | SFU: SiLU(G); Vector ALU: SiLU(G) ⊙ U |
| Down | [2048,1408] | [2048,5632] | 两个 MAC 池化计算 Z Wdᵀ，建议各负责不同输出行 |

权重文件没有 Gate/Up 融合、专家维度打包或 INT4/INT8 量化。执行 `X @ W.T` 是 Linear 的数学语义，
不要求在 HBM 中再存一份转置矩阵。运行后端可能有临时打包，不能由原始 checkpoint 判断。
Shared Expert 中间宽度是 Routed 的 4 倍，应通过可配置循环界限/分块复用阵列；不能错误地当成另一个 1408 宽专家。

## 2. 按输出维度分片

令某 Projection 权重 W[O,I]、逻辑分片数 P>0。片 p∈[0,P) 的输出行区间为
`[floor(p*O/P), floor((p+1)*O/P))`，宽度 r_p 为两端之差。保存 `W[row_begin:row_end,:]`，
BF16 载荷 `2*r_p*I` bytes，输入广播大小 `2*B_e*I` bytes，输出 `2*B_e*r_p` bytes。
每行 i 中列 j 的原始矩阵字节偏移为 `2*(i*I+j)`，硬件 bank/row 映射需另行指定。
各片互不重叠且覆盖完整输出，不需跨片求和；不能据此免除输入广播或输出搬运成本。

Gate/Up 使用相同输出行区间，配对 G/U 就地执行 SiLU 和 Hadamard，避免配对错位。
Down 按 2048 个输出行分片，每片需要完整 1408（Shared 为 5632）元素 Z。
因此 Gate/Up 的中间维度分片与 Down 的输出维度分片之间需要 Z 的 gather/broadcast 或分块多播；
BG Handler→PC Engine 与跨 PC 互联必须明确承担这项通信。
若 Down 的两个 MAC 各负责 1024 个不同输出行，可避免它们之间的部分和归并；
若改为按输入维度 K 分割，则必须增加 FP32 部分和规约，舍入次序也改变，不能当成同一种映射。

例如仅用于说明的 P=2（不是声称硬件有两个 PC）：Routed Gate/Up 各片 704 行，
每矩阵片 2,883,584 bytes；Down 各片 1024 行，同样 2,883,584 bytes。
Shared Gate/Up 各片 2816 行、Down 各片 1024 行，均为 11,534,336 bytes/矩阵片。
若阵列要求对齐，应记录 tile 行数、padding 与尾部 mask 的真实开销，不能静默补为零。

## 3. 缓冲、精度与调度

单 token Routed 的 BF16 X=4096 bytes，G/U/Z 各 2816 bytes，Y=4096 bytes；
Shared 的 G/U/Z 各 11264 bytes。若同时保留 X,G,U,Z,Y，逻辑张量载荷分别为 16640 与 41984 bytes。
这只是该保留策略下的张量总量，**不是 SRAM 下界或最终容量规格**：流水化可以复用，双缓冲、队列、
广播副本、FP32 部分和又会增加占用。B_e 个 token 时相应张量按 B_e 放大，FP32 输出片累加区为 `4*B_e*r_p` bytes。

BF16 乘数与 FP32 累加符合给定硬件设计目标，但模型权重不能证明参考 GPU 内核的实际累加格式。
真实 CPU 探针验证 BF16 Linear、SiLU、Hadamard、Down 与输出的可见 tensor dtype，不能证明内部每条指令精度。
以 Transformers eager BF16 路径为参考时，Projection 输出、激活、Hadamard 等边界需要对应的 BF16 舍入；
若将 FP32 Gate 累加值直接交给 SFU 或以 FP32 Z 送入 Down，将改变参考数值，需另行规定误差容限。
Router Softmax 明确为 FP32；Top-K 概率随后转回激活 dtype。Top4 **不重新归一化**。
MoE 的 `index_add_` 目标 tensor 在 BF16 路径中为 BF16，不能把“MAC FP32 累加”推广为“全路径 FP32 累加”。

B_e=1 时是 GEMV，B_e>1 时可合并成 Skinny GEMM，B_e=0 可跳过 Routed Expert。
Shared 对所有 token 执行。按实际 dispatch 聚合 token，并保留 inverse scatter 索引与概率。
批大小不等于每个 expert 的 B_e；需要使用真实路由 trace，才能估算矩阵复用和吞吐。
Gate/Up 并行将同时消费权重带宽，Shared SFU/Vector ALU 也存在仲裁，不能把“双 MAC”直接折算成 2×加速。

## 4. 算子覆盖与结论

| 算子 | 对 v1.0 的判断 | 必要动作或系统边界 |
|---|---|---|
| 无 Bias 三个 Linear | 双 MAC 形式匹配 | 支持 2048/1408/5632 循环界限及尾块；核对读带宽 |
| SiLU = x·sigmoid(x) | SFU 名称不足以证明支持 | 确认 sigmoid 或 exp/reciprocal、范围、近似误差与吞吐 |
| Hadamard | Vector ALU 形式匹配 | 逐元素乘法、G/U 对齐与缓冲 |
| Router [60,2048] | 可用 MAC 或 GPU | 另需 FP32 Softmax、Top-K、dispatch |
| Shared gate [1,2048] + sigmoid | 不能省略 | MAC/向量点积与 SFU；标量广播到 2048 输出 |
| Top4 概率缩放和 scatter-add | 通用 Vector ALU 不保证索引操作 | scale、indexed gather/scatter、顺序/精度控制，或 GPU 承担 |
| 24 层 RMSNorm/残差 | Expert 外部算子 | 可留 GPU；若整层下沉则增加 reduction/rsqrt 与残差加法 |
| Attention、RoPE、KV Cache | 本次 expert 核之外 | 由系统模型/其他单元处理，不能宣称整模型兼容验证完成 |

**结论：没有发现必须改变模型数学结构的障碍；核心 SwiGLU 可映射到现有双 MAC 思路。**
但现有描述不足以认证硬件已完整兼容。优先补齐/核验微码、SFU SiLU/Sigmoid、
Shared Expert 宽度、BF16 舍入、Z 重分布、概率缩放和 scatter-add。
Router/Softmax/Top-K 可留在 GPU，由接口显式传入 expert_id、token_id、BF16 activation、routing_weight；
若希望完整 MoE 下沉，必须确认这些控制/算子功能，缺失时扩展硬件或固件。
因此当前不建议凭模型形状重设计 MAC 阵列；是否需要新增单元，取决于未提供的 v1.0 指令集和互联。

`TODO: verify`：MAC lane/时钟/数据供给、PC/BG/Stack 组织、tile 对齐、共享 Buffer、DMA/TSV、
SFU 精度与延迟、FP32 累加/转换语义、路由接口及互联吞吐。本报告不填入虚构时延、功耗或性能提升。
"""
    (out / "ce_dp_pim_compatibility.md").write_text(compat)
    cats = storage["categories"]
    rows = "\n".join(f"| {name} | {v['parameters']:,} | {v['bytes']:,} | {v['GiB']:.9f} |" for name, v in cats.items())
    report = f"""# Qwen1.5-MoE-A2.7B 专家与硬件规格

## 目标与证据边界

本次检查固定官方模型 [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/tree/{revision})，
revision `{revision}`，实现固定 Transformers **4.46.3**。配置中的 `4.39.0.dev0` 是保存时标记，
不是本次运行版本。本目录的 `provenance.json` 保存来源文件 SHA256、每个完整 shard 的官方 LFS SHA256 比对和源码行号。
模型不通过自定义 remote code 实现，本次验证的是该固定 Transformers 原生 Qwen2MoE 实现。

完整八个 Safetensors 文件均通过官方 SHA256 校验；逐一读取**所有实际 Tensor** 的 shape、dtype、
stride、元素数、数据区间和内容 SHA256。检查全部 24 层、1440 个 Routed Expert、24 个 Shared Expert，
共 4392 张专家投影矩阵。全模型 meta 构造的 state_dict 与权重逐键逐形状匹配。
这不是仅依据 config 推断形状，也不是只抽查几个专家。所有详细条目见 `expert_matrix_shapes.json`。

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
| 独立性 | 参数对象与文件存储独立 | meta 对象身份、非重叠 offsets、每矩阵 SHA256 |

专家矩阵内容全部不同：`{architecture['layer_weights_independent']['distinct_expert_matrix_contents']}`。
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
单 Routed Expert：**{storage['one_routed_expert']['bytes']:,} bytes = {storage['one_routed_expert']['MiB']} MiB**，
{storage['one_routed_expert']['parameters']:,} 参数。
单 Shared Expert：**{storage['one_shared_expert']['bytes']:,} bytes = {storage['one_shared_expert']['MiB']} MiB**，
{storage['one_shared_expert']['parameters']:,} 参数。

每层 Routed 60 个共 {storage['per_layer'][0]['routed_bytes']:,} bytes；加 Shared 后为
**{storage['per_layer'][0]['expert_total_bytes']:,} bytes = {storage['per_layer'][0]['expert_total_bytes']/2**20} MiB**。
再加 Router 与 Shared gate 为 {sum(storage['per_layer'][0][k] for k in ('expert_total_bytes','router_bytes','shared_gate_bytes')):,} bytes。

| 全模型分类 | 参数量 | bytes | GiB |
|---|---:|---:|---:|
{rows}
| 全模型 | {storage['all_model']['parameters']:,} | {storage['all_model']['bytes']:,} | {storage['all_model']['GiB']:.9f} |

全部专家（Routed + Shared）合计 **{storage['all_experts']['bytes']:,} bytes = {storage['all_experts']['GiB']} GiB**。
全部模型参数载荷约 {storage['all_model']['GB_decimal']:.6f} GB；模型名 A2.7B 不代表常驻总参数量。
文件头和索引不计入上述参数载荷；完整 shard 文件合计 {storage['checkpoint_files']['bytes']:,} bytes。
这些不是单 Stack/单 GPU 容量：尚未决定分布、复制、ECC、对齐、KV 和缓存开销。

每 token 每层选中 Top4 + Shared 的 FFN 逻辑权重载荷为
{storage['active_ffn_weights_per_token_per_layer']['bytes']:,} bytes = {storage['active_ffn_weights_per_token_per_layer']['MiB']} MiB；
FFN MAC 数为 {storage['ffn_macs_per_token_per_layer']:,}，不含门控、激活和组合。
按 1 MAC=2 FLOPs 时可再乘 2。它不是实测内存流量，也不是端到端吞吐；批处理可复用权重。

## 精度

实际全部 {sum(precision['weight_storage_dtype_counts'].values())} 个 checkpoint tensor 均为 `torch.bfloat16`。
CPU PyTorch {precision['runtime']['torch']}、无 autocast、真实权重的 16 个独立 FFN probe 覆盖
Routed L0/E0、L12/E17、L23/E59 和 L0 Shared，B_e=1/3，BF16/FP32 两种计算模式；
另外运行真实完整 L0 MoE 的一个 BF16 token。随机输入不是上游 Attention 实际激活。

| 项目 | 本次观察/结论 |
|---|---|
| Weight storage | 实际 BF16；显式 FP32 probe 将同一权重转 FP32 |
| Activation/MAC operand tensor | BF16 模式 BF16；显式 FP32 模式 FP32 |
| Gate/Up、SiLU、Hadamard、Down/output | probe 中随所选 BF16/FP32 模式 |
| Router logits | BF16 probe 为 BF16 |
| Router Softmax | 源码显式 FP32，probe 确认 |
| 选中概率 | FP32 Top-K 后 cast 回 BF16 |
| Shared sigmoid 与加权输出 | BF16 probe 为 BF16 |
| MoE combine 目标 buffer/output | BF16 probe 为 BF16 |
| MAC 内部 accumulator | **未知/后端相关**，Python hook 不能证明；不能以 BF16 dtype 推断 |
| CE-DP-PIM FP32 accumulator | 用户提供的设计契约，尚未硬件验证 |

所有 probe 的源码 forward 与显式公式输出逐位一致、输出有限，见 `runtime_probe.json`。
未运行 CUDA kernel、完整 24 层推理或性能仿真。不同加载 dtype、autocast、融合内核和累加策略可能改变数值。

## CE-DP-PIM 与交付文件

核心 SwiGLU 适合 MAC-G/MAC-U 并行 Gate/Up，Down 使用双 MAC 的不同输出行，
Shared SFU 执行 SiLU/Sigmoid、Vector ALU 执行 Hadamard/概率缩放。
完整设计仍需确认 Shared 宽度、Z 重分布、路由与 scatter-add、BF16 舍入、共享带宽。
详见 [兼容性与分片公式](ce_dp_pim_compatibility.md)，不根据模块名称认定已实现算子。

机器可读文件：`expert_architecture.json`、`expert_ffn_structure.json`、`expert_matrix_shapes.json`、
`expert_precision_report.json`、`expert_storage_report.json`。证据附加文件包含全部 shard header、
`provenance.json`、`runtime_probe.json`、`artifact_hashes.json`。运行步骤和测试说明见上一级 `README.md`。
直接值：权重 shape/dtype/offset/stride、模块属性、probe dtype；推导值：参数/字节聚合、MAC、分片和缓冲公式；
未知值：GPU 实际累加精度及 CE-DP-PIM 的未提供硬件参数。
"""
    if range_evidence:
        report = report.replace("每个完整 shard 的官方 LFS SHA256 比对", "每个 shard 的官方预期 LFS SHA256（未全文件验证）")
        report = report.replace("完整八个 Safetensors 文件均通过官方 SHA256 校验；逐一读取**所有实际 Tensor** 的 shape、dtype、\nstride、元素数、数据区间和内容 SHA256。", "通过 HTTP Range 读取完整八个实际 Safetensors 文件的序列化张量目录，逐一提取全部 4659 个 Tensor 的 shape、dtype、\n元素数和数据区间；行主序布局来自 Safetensors 格式契约。**全文件 SHA256 未验证**，不能宣称已检查全部数值载荷。\n另外下载 14 个完整真实 Tensor 载荷（12 个专家矩阵及 Router/Shared gate），记录实际下载 bytes 的 SHA256，\n用于 CPU 实例化和 forward 测试。完整下载脚本保留，可选全文件模式能追加官方 LFS SHA256 复核。")
        report = report.replace("不是只抽查几个专家", "专家结构覆盖全量、数值计算使用抽样载荷")
        report = report.replace("这不是仅依据 config 推断形状，也专家结构覆盖全量、数值计算使用抽样载荷。", "形状依据实际权重文件头；专家结构覆盖全量，数值计算使用抽样载荷。")
        report = report.replace("meta 对象身份、非重叠 offsets、每矩阵 SHA256", "meta 对象身份与非重叠 offsets；内容 SHA256 仅覆盖抽样矩阵")
        report = report.replace("专家矩阵内容全部不同：`None`。", "跨层参数在源码和序列化存储上独立；未对所有矩阵数值作内容相等性检查，不能证明所有内容均不同。")
        report = report.replace("实际全部 4659 个 checkpoint tensor 均为 `torch.bfloat16`。", "全部 4659 个实际 checkpoint 序列化 tensor descriptor 均标记 BF16；其中 14 个完整载荷按该 dtype 解码为实际 `torch.bfloat16` Tensor。")
        report = report.replace("另外运行真实完整 L0 MoE 的一个 BF16 token。", "另外用实际 Router/Shared gate/Shared Expert 运行 BF16 路径；未执行完整 L0 MoE 的 Routed 聚合。")
        report = report.replace("| MoE combine 目标 buffer/output | BF16 probe 为 BF16 |", "| MoE combine 目标 buffer/output | 源码分配为 input dtype；本次未对完整聚合作 runtime probe |")
        report = report.replace("所有 probe 的源码 forward 与显式公式输出逐位一致、输出有限", "16 个 FFN probe 的源码 forward 与显式公式输出逐位一致、输出有限；Router/Shared probe 单独记录 dtype")
        report = report.replace("直接值：权重 shape/dtype/offset/stride、模块属性、probe dtype", "直接值：权重序列化 shape/dtype/offset、模块属性、probe dtype；格式推导：连续行主序 stride")
        report += "\n本次证据模式为 `--range-evidence`。这是完整结构审查与数值载荷抽样，不等同于完整 checkpoint 的数值/文件完整性审查。\n"
    report = report.replace("见上一级 `README.md`", "见实验根目录 `README.md`（../../README.md）")
    (out / "qwen_moe_hardware_spec.md").write_text(report)

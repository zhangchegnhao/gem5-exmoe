# Qwen1.5-MoE-A2.7B → CE-DP-PIM v1.0 兼容性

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

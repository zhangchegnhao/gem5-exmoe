# Sieve 原文硬件核查

核查日期：2026-12-01。本文为文献证据记录，不是已实现或已验证的仿真配置。

## 来源与范围

- 论文：**Sieve: Dynamic Expert-Aware PIM Acceleration for Evolving Mixture-of-Experts Models**。
- 作者：Jungwoo Kim 等；arXiv:2605.11277v1，2026-05-11。
- [版本与摘要](https://arxiv.org/abs/2605.11277v1)
- [原文 HTML](https://arxiv.org/html/2605.11277v1)
- [原文 PDF](https://arxiv.org/pdf/2605.11277v1)
- 本次直接阅读 HTML 正文的 §2.2、§4、§5、§6、§7.1 及相关结果解释，视觉检查 Fig.7 原图。
- Table 1 与用户此前提供的截图一致。不是此前 TokenStack 的 arXiv:2605.05639。
- 以下区分“正文明确”“由表计算”和“仍未确定”。未检查作者仿真源码，不能将引用前作的全部参数自动视为 Sieve 参数。

## 1. 拓扑：正文明确

证据：[§4 Memory Model / Interconnect Model](https://arxiv.org/html/2605.11277v1#S4)、
[Fig.7](https://arxiv.org/html/2605.11277v1#S4.F7)。

每 GPU 连接自己的多个 HBM-PIM Stack，每 Stack 由多个 HBM-PIM Die 组成。
PIM Die 是常规 HBM Die 加入 PIM 处理单元，通过损失存储容量维持近似相同 Die 面积。
Fig.7 的堆叠示意中，DRAM 层均标为 HBM-PIM Die；未展示普通容量层和 PIM 计算层的混合。
因此，用“全 HBM-PIM 内存组织”概括论文实验是有正文和图示支持的。

Fig.7 左侧画出八个 HBM-PIM Die 框，但 §4 只说多个 Die，Table 1 未单独指定 Die/Stack。
“示意图画八层”应与“正式实验参数明确固定八层”区别记录；不能再用 Bank 数直接反推 Die 数。
图底部标 Interposer，不能据此自行添加 Base Die SRAM、DMA、TSV 或量化模块参数。

GPU 间通过 NVLink 互连。一个 HBM-PIM Die 只能通过其所属 GPU 被访问。
访问远端专家的 Token 必须经远端 GPU，不能假设 GPU 可等成本直接访问任意 PIM。
§7.2 还指出商业 PIM 缺少直接跨 PIM Channel 的数据传输；论文没有建立全局 PIM 交换网络。

## 2. 权重位置与执行位置

证据：[§4 Memory Model](https://arxiv.org/html/2605.11277v1#S4)、
[§6.1](https://arxiv.org/html/2605.11277v1#S6.SS1)。

专家参数存储在 HBM-PIM DRAM 中，按 GPU 间 EP/TP 配置分布。
Sieve 决定专家在哪里执行，不因选择 GPU/PIM 而要求在两个独立内存池之间迁移权重：

- GPU 路径：将权重从 HBM-PIM 读入 GPU 片上存储，执行 grouped GEMM。
- PIM 路径：输入 Token 下发 PIM，PU 访问本地 Bank 中权重，结果读回 GPU。
- EPLB 若启用，可能发生 GPU 间专家迁移；这是另外的机制。

“GPU 片上存储”是论文的数据流描述，不能解读为所有专家权重可同时常驻寄存器/共享内存。
正文没有给出完整片上缓存/分块实现。

## 3. GPU 与 HBM-PIM 参数

证据：[Table 1 / §7.1](https://arxiv.org/html/2605.11277v1#S7.T1)。

| 参数 | 论文值 | 范围/说明 |
| --- | --- | --- |
| GPU | B200 | 系统性能模型参数化 |
| FP16 throughput | 2,250 TFLOPS | GPU 预算，不是 PIM 算力；表中未另注明 dense/sparse |
| HBM-PIM bandwidth | 8.0 TB/s | 每 GPU 的内存带宽预算，不是已明确的 Bank 内部总带宽 |
| HBM-PIM stacks | 8 | 每 GPU |
| HBM-PIM capacity | 96 GB | 每 GPU，论文按 192 → 96 GB 减半 |
| NVLink BW | 900 GB/s / direction | GPU 互连参数；不能为每个 peer 独立重复分配全额 |
| NVLink latency | 0.8 μs | 仿真假设 |
| HBM generation | HBM3E | 实验采用的 PIM 内存模型 |
| Pin rate | 8.0 Gbps | bit/s，不是 byte/s |
| Pseudo-channels/stack | 32 | 不等于 32 DRAM Die |
| Banks/pseudo-channel | 24 | 不等于 24 PIM 单元 |
| Page size | 1 KB | HBM 配置字段，不能当成 KV 管理 Page |
| Compute density | 1 op/byte | 文中未进一步明确分母通路和 op/MAC 计数，不单独推导峰值 |

由表计算、而非新增论文参数：

- 单 GPU pseudo-channel 数：8×32=256。
- 单 Stack Bank 数：32×24=768；单 GPU 总 Bank 数：8×32×24=6,144。
- 均匀容量分布下单 Stack：原始 24 GB → PIM 后 12 GB。
- 以上 Bank 总数不能当作 PU 总数；不能额外乘未确认的 Die 数，导致重复计数。
- 96 GB 是总存储容量，不是 96 GB 常规 HBM 再加 96 GB PIM。
- 50% 为论文采用的面积/容量折衷，不是所有 PIM 架构的一般定律。

原文不解释其 192 GB 起点与此前查到的 DGX B200 产品页 180 GB/GPU 口径差异。
复现实验应保留原文配置，并独立标记容量单位/产品口径待确认，不自行归因于 ECC。

### DRAM 时序

原文 tCK≈0.50 ns；以下 ns 换算由该 tCK 推导。

| 参数 | 原值 | 换算 |
| --- | --- | --- |
| tRCD / tRP / tCL | 各 28 cycles | 各 14 ns |
| tRAS | 68 cycles | 34 ns |
| tRC | 96 cycles | 48 ns |
| tWR | 32 cycles | 16 ns |
| tCCD_S / tCCD_L | 2 / 4 cycles | 1 / 2 ns |
| tRRD_S / tRRD_L | 6 / 6 cycles | 3 / 3 ns |
| tFAW | 12 cycles | 6 ns |
| tREFI | 3,900 ns | 7,800 cycles |
| tRFC | 400 ns | 800 cycles |

tREFI/tRFC 在原表已经以 ns 给出；不可再次乘 tCK。tCK 是 DRAM 模型时钟，不是 GPU/PU 频率。

## 4. 计算、命令与并发

证据：[§2.2](https://arxiv.org/html/2605.11277v1#S2.SS2)、
[§6.2](https://arxiv.org/html/2605.11277v1#S6.SS2)、
[§7.1](https://arxiv.org/html/2605.11277v1#S7.SS1)。

- PIM 近 Bank 计算；同一 PIM Channel 中的 PU 在一次 GEMV 共享同一个输入向量。
- Token 输入发送到各 PIM Channel 的 global buffer；权重对应行激活到 PIM row buffer；
  执行点积/GEMV，结果返回 GPU。
- 原文以 NeuPIMs 举例：PIM_GWRITE 对应输入分发，PIM_GEMV 对应 GEMV 与结果返回。
  这是兼容接口示例，不是 Sieve 新增指令，也不能声称它完整规定了仿真器的所有 opcode。
- GPU 上的 custom kernel 根据运行时地址、尺寸和调度结果发出 PIM 命令。
- skinny GEMM 拆成按 Token 串行 GEMV，例如三个 Token 对应三次 GEMV。
- 本地专家参数在所属 GPU 的全部 PIM Channels 中均匀切分（TP）；GPU 之间使用 EP。
  不将不同 Bank 独立当成任意 Expert 的处理器，也不采用每 Channel 一个 Expert 的布局作为 Sieve 默认布局。
- §7.1 明确仿真包含 NeuPIMs **dual row buffers**；基线共享 **separate DRAM/PIM command paths**。
  这些是支持重叠的硬件前提；不能只加一个 PIM 算力参数便认为已复现。
- 双行缓冲/独立命令路径不等于 Bank、刷新、数据通路和供电约束全部独立。
  论文依靠 Ramulator2 检查 DRAM/PIM 命令时序，而没有列出完整共享资源矩阵。
- §6.1 的 DAG 保留 Dispatch、权重加载、输入下发、GPU/PIM 完成及输出归并之间依赖。
  调度器的 max(Tcomm,Tgpu,Tpim) 是选策略的估算，不应替代整个系统的执行 DAG。

Sieve 在 §4 的“no hardware modifications”指相对于其采用的 PIM 底座无需新增硬件/命令；
不是说未改装的商用 B200/HBM3E 已具备上述 PIM 功能。

## 5. 模拟方法与精度

证据：[§5.1](https://arxiv.org/html/2605.11277v1#S5.SS1)、
[§5.2](https://arxiv.org/html/2605.11277v1#S5.SS2)、
[§7.1](https://arxiv.org/html/2605.11277v1#S7.SS1)。

- DRAM/PIM：基于 Ramulator 2.0 和 Duplex 的仿真，原文称命令周期精确。
- GPU：采用 Duplex 的性能模型，专家以 grouped GEMM 执行；不能推断完整 SM、寄存器、缓存/指令仿真。
- Token→Expert 分布：真实 GPU 跑模型，从 HH-RLHF、MATH-500 请求收集。
- 默认 **权重与激活为 bfloat16**；Table 1 的 FP16 throughput 不能据此改写为实验全程 FP16。
  PU 的内部累加精度、BF16/FP16 支持细节仍未完整公布。
- 调度器：GPU compute 用 FLOPs/peak，GPU offchip 用 bytes/BW，并取较大者；通信采用数据量/带宽估计。
  PIM 使用按 Token 数索引的运行时 EMA 成本表，未见样本时才采用 roofline fallback。
- 调度器在 B200 上处理 DeepSeek-R1 某 MoE 层的示例开销约 20 μs；原文说评估包含该开销。
  这不是每个模型、batch 都固定 20 μs 的完整标定表。
- 模型实验 GPU 数：GPT-OSS-120B 为 4，Qwen3.5-397B-A17B 为 8，Qwen3-30B-A3B 为 1。
  每 GPU 各自有 8 个 HBM-PIM Stack；不能把“8 Stack/GPU”误当作“系统固定 8 GPU”。
- NoExp、AllExp、PIMoE、Sieve 使用相同硬件底座，比较专家调度；NoExp 仍将 Attention 放 PIM。
  不应把它们称为各篇前作不同硬件的原样完整复现。

## 6. 原文未充分规定的细节

以下标记 TODO: verify，需作者 artifact/配置、源码或前作中实际继承配置来补齐：

1. 每 Stack 的实验 Die 数以及 Die/PC/Bank 物理映射（Fig.7 是八层示意）。
2. PU 与 Bank/Bank pair 的对应关系、PU 数量、SIMD/MAC 数量和频率。
3. 内部操作数、乘法及累加精度；不能由 BF16 存储格式推出全部计算精度。
4. global buffer、寄存器、双行缓冲的具体容量与端口。
5. PIM 内部总带宽、TSV 和 Base Die 独立链路预算及公平/优先级仲裁策略。
6. 1 op/byte 的严格定义及推导 PIM 峰值所需基准。
7. FP16 2,250 TFLOPS 的 dense/sparse 口径和 GPU 模型全部效率/启动开销参数。
8. 完整命令集、队列深度、地址映射、刷新方式和 PIM/普通访问冲突规则。
9. NVLink/NVSwitch 的具体拓扑、集合通信算法及争用模型。
10. 容量 GB/GiB 的仿真字节换算、模型权重/KV 分配和容量可行性检查。

本次在论文正文/摘要页未发现作者模拟器仓库直链，不代表整个网络不存在公开实现。

## 7. 对当前工程的影响

1. 若新增 Sieve 对照，建立独立 B200 + 全 HBM3E-PIM profile，保留现有 A100a + TokenStack profile。
2. 先确认双行缓冲和独立命令路径，不能默认现有 AttAcc 修改版 Ramulator2 与该底座等价。
3. 明确 BF16 与当前 FP16 配置的差异；不要仅因均为 16 bit 就忽略指令/数值语义。
4. 实现 Expert 在本地 PIM Channels 间的 TP 数据布局、串行 GEMV 和 GPU grouped GEMM 模型。
5. 将 GPU 间 NVLink 通信与 Stack 内 TSV/通道争用分开建模。
6. TokenStack 的 Capacity/Compute 分层迁移和 Sieve 的执行位置选择是不同维度，原则上可组合；
   组合后必须显式加入热数据所在层、PIM 能力覆盖范围与迁移开销。

本次仅新增此核查记录；未修改模拟器、参数或实验结果，也未运行硬件仿真。

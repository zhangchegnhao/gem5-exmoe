# MoE Decode Expert Load Profiling 实验方案

> Task 03 更新（2026-11-30）：真实 Mixed 256×2048 输入和六组 Batch Manifest 已冻结，CPU 闭环及本地备份恢复已验收。当前可进入短时 A100 Pilot；完整 checkpoint、CUDA/显存/真实路由等价尚未验证。当前执行状态以 [Pilot 准入报告](a100_pilot_readiness_report.md) 为准。

状态：Task 01 静态模型规格沿用，Task 02 本地实现与 Task 03 输入冻结已完成；未下载完整权重、未执行 A100 实验。以下仓库初始盘点为 Task 01 历史记录。

配套文档：[租赁配置](a100_rental_requirements.md)、[数据契约](router_trace_data_schema.md)、[执行手册](router_trace_execution_runbook.md)、[任务拆解](router_trace_task_breakdown.md)。

## 1. 目标与边界

从 `Qwen/Qwen1.5-MoE-A2.7B` 的实际 Expert Dispatch 提取 Decode 路由，形成每个独立 batch 的整数张量 `N[t,l,e]`，并保留零负载 Expert。负载是有效 Token 分配数，不是 routing weight 之和、算子调用数或 GPU 时间。原始路由用于核验，聚合结果用于后续两状态在线调度回放。

固定目标：A100、BF16、Prompt=2048 个有效 Token、Decode Length=128、BS={1,4,8,16,32,64}、Mixed。本轮已冻结 M256、三次相同排列独立进程重复、greedy、四域各25%、128输出+终点探测；配置见工作负载包 frozen/，没有改动模型配置。Decode-only 指只记录 Decode，推理仍必须运行 Prefill 建立 KV Cache。

本阶段只测真实 GPU 模型的路由负载。不实现 GPU/PIM 放置、权重迁移、能耗优化、MTS/WFA 或预测器；不把商用 A100 说成具有 TokenStack PIM。Storage Layer 在本研究中对应普通 DRAM 权重驻留域，Compute Layer 对应 PIM 权重驻留域；现有工程中的冷/热 KV 迁移不是已经实现的 Expert 权重迁移。

## 2. 工程审查与复用决策

根仓库：`/home/ubuntu22/gem5`，分支 `main`，HEAD=`580be57ba65b8d0541719782500762a2ef49ae97`。任务开始时存在 `M README.md`、`?? benchmarks/`，本轮保留。已有 `docs/` 仅发现 `GIT_WORKFLOW.md`，没有本次五份同名文档。

```text
gem5/
  gem5-src/                         保留的 gem5 源码及 X86 编译产物
  attacc_simulator/                 AttAcc 分析模型
    ramulator2/                    修改版 HBM3/PIM、TokenStack 时序模型
  benchmarks/a100/                 未提交的实机算子微基准工具
  experiments/attacc_baseline_20261104/  原始 HBM/PIM smoke 记录
  experiments/tokenstack_arch_20261104/ 拓扑、KV 迁移、合成 GPU 系统实验
  docs/experiments/                本轮新增规划文档
  provenance/、scripts/            既有版本溯源与验收工具
```

| 检查项 | 证据（仓库相对路径、行号） | 本次判断 |
|---|---|---|
| 算子 Router | `benchmarks/a100/operators.py:71` | 随机 x/w，FP32 softmax/topk，且无条件归一化；不能当真实 Qwen 路由 |
| 合成 Dispatch | `benchmarks/a100/operators.py:82` | balanced/skewed 人造分配；不能复用为真实 Trace 来源 |
| 示例尺寸 | `benchmarks/a100/configs/moe_decode_example.json:3` | H4096/I14336/E8/top2/FP16，明确 synthetic；与 Qwen 不同 |
| 运行与状态记录 | `benchmarks/a100/run.py:78` | 可借鉴独立输出目录、失败 manifest、源码快照、命令和环境记录；其算子 case 循环不是模型 Decode 循环 |
| 纯工具函数 | `benchmarks/a100/common.py:34`、`:42`、`:152` | canonical/digest、原子 JSON、分位数可复用；`:49` 的配置 schema、`:117` 的内存估算不适用于本模型 |
| 环境采集 | `benchmarks/a100/collect_env.py:12`、`:21` | 可直接复用，补充真实模型 revision、tokenizer/hash、CUDA 后端和模块清单 |
| 导出与打包 | `benchmarks/a100/export_results.py:15`、`package.py:16` | 借鉴拒绝残缺结果、校验和；现有导出只识别算子计时，打包器不包含新子项目，不能直接用来导出 Router Trace |
| AttAcc 模型 | `attacc_simulator/src/model.py:84`、`:98`、`:169`；`src/config.py:204` | 构建 FLOPs/访存尺寸分析模型；没有真实 Transformer 权重推理，模型表未列 Qwen MoE |
| TokenStack GPU | `experiments/tokenstack_arch_20261104/gpu_system.py:83` | `ceil(FLOPs/(peak×utilization))` 等系统估算；不能生成真实 Token/Expert 选择 |
| 内存回放 | `experiments/tokenstack_arch_20261104/ramulator_bridge.py:23`、`:58` | 接口对象是 DRAM/PIM retirement，不是 Router 行；后续需另写工作负载转换器 |
| 迁移 | `experiments/tokenstack_arch_20261104/kv_pipeline.py:74` | KV page migration graph，不是 Expert 权重迁移实现 |
| 历史结果 | `benchmarks/a100/VALIDATION.md:1`、`experiments/attacc_baseline_20261104/results/20261104-repro-check/summary.csv:1` | 前者记录 CPU 检查，无 A100 实测；后者为模拟周期 273/822/2094，非模型路由 |

对当前仓库相关 Python/JSON、README、实验目录执行了模型加载、Qwen、Mixed、Router、generate、decode 等检索；未发现真实模型加载器、Tokenizer/数据集管线、模型 Decode 循环、真实 Router Trace 或 Mixed 定义。没有发现本项目内 LLMSimulator checkout；不能由此声称全机器未安装。gem5 Ruby 的 Router 是片上网络组件，与 MoE Gate 无关。

版本与环境：

- gem5 源码干净，`v24.1.0.3`，commit=`b9da2bfe1e21f6efa2730edd4e80e58c5d965458`；现有 `gem5-src/build/X86/gem5.opt`，构建信息 `BUILD_GPU=False`。未重建/运行。
- AttAcc=`c60005143a6b492d7ef83231723386478b59a506`；Ramulator2 base=`b7c70275f04126c647edb989270cc429776955d1`，后者有大量修改及未跟踪 PIM/TokenStack 源码。二进制在 `attacc_simulator/ramulator2/build/ramulator2`。不能用 base commit 代表完整当前实现。
- 系统 Python 3.10.12，无 torch/transformers/datasets/pyarrow/safetensors/numpy；`nvidia-smi` 无法连接 NVIDIA 驱动。32 个逻辑 CPU，约 15 GiB RAM，工作区约 313 GiB 可用磁盘（检查时）。`.venvs/attacc` 存在，不改动。
- `benchmarks/a100/requirements.txt` 固定 torch 2.5.1；根依赖是 PyYAML。旧验证文档提到的 `/tmp/tokenstack-a100-check-20261125` 环境目前不存在，不能当作现成开发环境。
- 旧 AttAcc README 写“根目录不是 Git 仓库”，已与本次实际 Git 检查不符；本次按实时检查记录，未改写历史文档。

后续建议新增独立 `benchmarks/router_trace/`，复用少量纯函数并明确依赖/打包路径，避免复制整个微基准，也不把其 schema 强塞入新任务。已有仿真代码无需修改。本轮只新增五份文档。

## 3. 官方配置、实现和索引的交叉核验

本次只获取小文件到临时审查目录，没有获取权重。模型 revision 固定为 `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`，采用 **Transformers v4.46.3 源码**做实现审查，不把 config 的 `4.39.0.dev0` 当作已安装版本。

来源：

- [固定模型 config](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9/config.json)
- [权重索引](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9/model.safetensors.index.json)、[模型说明](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9/README.md)
- [Transformers modeling 源码](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L656)、[configuration 源码](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2_moe/configuration_qwen2_moe.py#L173)
- [generation config](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9/generation_config.json)、[tokenizer config](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/blob/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9/tokenizer_config.json)

| 项目 | 核验结果 | 依据 |
|---|---|---|
| 类与模型类型 | Qwen2MoeForCausalLM / qwen2_moe；Base 模型 | config；不能切换为 Chat checkpoint |
| Transformer 层 | 24 | num_hidden_layers |
| 实际 MoE 层 | 24，物理层号 0…23 | decoder_sparse_step=1；config 未给 mlp_only_layers，v4.46.3 默认 []；建层条件 modeling:725；索引逐层包含 experts.0…59 |
| Routed Expert | 每层 60，ID 0…59 | num_experts；索引共 4320=24×60×3 个专家矩阵 |
| Top-K | 4，不丢 Token，无容量截断路径 | num_experts_per_tok；modeling:679–707 的实际 dispatch |
| Shared Expert | 每层 1 个，intermediate=5632 | modeling:669、:709；索引 72=24×3 个 shared 矩阵；不计入 E=60 |
| Expert FFN | Routed intermediate=1408，SiLU gated MLP | config；modeling:293 |
| Attention | H=2048，Q heads=16，KV heads=16，head_dim=128 | config 与 attention 构造；此模型不能套 KV heads=8 的 GQA 估算 |
| Router | bias-free Linear(2048,60) → FP32 softmax → topk(4) | modeling:664、:677–680 |
| Routed weight | norm_topk_prob=false，不做 top-K 归一化；随后 cast 为 hidden dtype | modeling:681–684；四个 weight 的和不要求等于 1 |
| Shared weight | sigmoid(shared_expert_gate(hidden)) | modeling:710；独立门控，不属于 Top-K softmax |
| Dispatch | one_hot → 每 Expert 的 where 得到 slot idx/token top_x → gather → Expert FFN → weight → index_add_ | modeling:692–707；循环也可能调用空输入 Expert，调用次数不能充当负载 |
| 原生输出 | router_logits；不返回实际 selected_experts 或执行权重 | modeling:715、:1390；启用 output_router_logits 还触发 aux loss 路径 |
| 参数与文件 | 14,315,784,192 BF16 参数；索引 payload 28,631,568,384 B；8 shards | HF 模型 API 元数据与 index.total_size 相符；未实际加载核验 |
| 上下文 | config max_position_embeddings=8192；关闭 sliding window | 2048+128 在范围内；tokenizer 声明 32768 不取代模型限制 |
| EOS | model config=151643；generation config=[151645,151643] | 自然 EOS 模式显式采用 generation config 集合并写入 manifest |

正式加载仍需枚举 `model.model.layers`、检查 MLP 类型/Expert 列表、dtype 和参数总量；发现差异就停止，不能修改 config 让断言通过。

审查文件 SHA256（下载内容原字节，可用于复核，后续执行包必须保存这些原文件）：

```text
config.json                     d0b1cd8f35beccb75211c06940da3274ea986363792ab0ececb60d4ec03dd8c6
model.safetensors.index.json     ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53
modeling_qwen2_moe.py            cbe519cba783a4f3f2909396c66687b703a1f88c7ec4fc31909639abca382391
configuration_qwen2_moe.py       c13a485fd516eb1a586b5112304c44280a71e5be8a3efef7cf85302edb2b762a
generation_config.json          c5b514da80320749cd57c739c26ddfe44834976109739779a477b60ccde29fb2
tokenizer_config.json           d30087dd5f3fe386f6d6c029a449798f118ff0afde8824c4d618eb9523d931e6
```

## 4. 推荐提取技术：直接记录实际 Dispatch 中间量

推荐固定 HF eager MoE 实现，attention 使用 SDPA，`eval()`、`inference_mode()`、BF16，关闭 compile/CUDA Graph、训练、dropout、量化和自动 CPU offload。模型及 KV 全在单卡；attention backend 和 Prefill 分块协议保持一致。

在隔离环境中为 `Qwen2MoeSparseMoeBlock.forward` 做**小范围、可审计的记录适配**：按固定源码保留原运算及顺序，只在实际 topk/可选归一化/cast 完成之后、one_hot 之前，将这一次的 `selected_experts`、`routing_weights` 交给 recorder。实例级适配保留原 Parameter 对象及 state_dict 名称，保存 upstream 文件和补丁 SHA；不修改系统安装或旧工程环境。必须检测源码 hash 和模块类型，版本不匹配拒绝打补丁。adapter 已在 Task 02 实现并通过 CPU 微型真实模型类测试；真实 checkpoint 等价仍为 Pilot gate。

记录 context 由外层显式设置 `phase, batch_id, decode_step, request_ids, active_mask, input_token_ids, forward_id`。仅 `phase=decode` 且 q_len=1 时 recorder 接收数据；Prefill（包括长度恰好为 1 的末块）、warmup、验证 forward 都不进入正式 Trace。原始记录使用实际输入 hidden 对应的 Token，而不是这次预测的下一个 Token。

正确性 smoke 额外在 `where(expert_mask[e])` 处记录 `(e,top_x,idx)` dispatch witness，并由 Expert pre-hook 统计 `current_state.shape[0]`。逐 token/slot 比较 witness 与实际 topk，逐 expert 比较输入行数与计数。审查实现无 drop/capacity，因此正式运行通过验证后只留紧凑路由 tap；若未来实现引入 drop，必须改成 dispatch 后的 accepted route，不能沿用该假设。

`routing_weight` 默认保存 **BF16 执行权重转存为 FP32**，该转存不恢复被舍入精度；可另存 softmax 的 FP32 selected probability 作诊断，但禁止混写。Shared Expert 记录独立行/独立表，load=有效 Token 数；其 sigmoid weight 可选，缺失用 null。

为何不用简单 Gate hook：Linear hook 只能看到 logits，MoE output hook 同样拿不到局部 topk；重算 softmax/topk 在 ties、dtype 或实现变更时不构成实际 dispatch 的证据。原生 `output_router_logits=True` 同理只适合诊断，而且 v4.46.3 CausalLM 会运行额外 aux-loss 计算；正式采集关闭。专家 pre-hook 本身能验证负载但无法可靠恢复 token identity/slot/weight，不能单独满足原始 Trace 契约。

备用方案：若不能使用实例适配，维护对固定 Transformers 文件的独立最小补丁，在实际 `where`/调用点直接记录 accepted `(top_x,idx,expert)`；用相同等价测试验收。这更依赖版本，但仍是真实执行路径。若两者都无法实施，只能产出标记 `route_origin=recomputed_logits` 的诊断数据，不得作为本任务正式完成结果。

开销控制：不留 hidden/完整 logits/attention 张量；detach 路由并复制到预分配 GPU 小缓冲，以完整 step 或 8–16 steps 为单位批量转 CPU，转换列式数据后异步写 Parquet。最大 BS64、128 steps 的 indices(int64)+weights(float32) 约 9 MiB（不含 Shared），可整 batch 缓存后落盘。队列有容量上限，满时背压或失败，不能丢行；CPU `.item()`/`.cpu()` 不放在每 expert 内。先用安全同步副本验证，再优化 pinned memory/event 生命周期，不能边复用缓冲边异步读取。记录无 tap/tap 的 time、peak memory、writer backlog；允许建议的 ≤10% 中位开销目标未达标时优化，绝不以减少记录绕过正确性。采集耗时不能作为无侵入模型吞吐。

## 5. Decode 边界与两种模式

令 Prompt 为 x[1…P]，P=2048；Prefill 消费 x，最后位置 logits 选择 y1。**Prefill 不是 Decode step 1**，其最后 Token 的 Router 记录也不能混入。

定义 `decode_step=t`（从 1 起）为消费 y_t、使用已缓存 Prompt+y[1…t−1] 的单 Token forward；输入位置 `position_id=P+t−1`，输出 logits 对应 y_(t+1)。在无提前 EOS 的标准 `max_new_tokens=128` 生成中，只有 127 次这种 forward，张量 S=127。

为同时保留“128 个输出 Token”及“128 次完整 Decode forward”，推荐显式协议 `generated_token_budget=128, trace_forward_budget=128, terminal_probe=true`：Prefill 选择 y1；t=1…127 消费 y_t 并选择 y_(t+1)；t=128 再消费 y128，**丢弃下一 Token logits，不选择/输出 y129**。第128次是额外终点探测，标记 `terminal_probe`，可在后续分析排除。S=128；最终 KV 长度=2176。它不是普通 generate(128) 的原始执行成本。备选严格标准生成模式保持 128 输出、S=127；不可静默补零或伪称128次。调用 generate(129) 也能产生128次单 Token forward，但改变输出预算，本方案不默认采用。

| 模式 | 规则 | 用途/局限 |
|---|---|---|
| A 固定活跃 Batch（主实验） | greedy；明确忽略 EOS 停止，继续选择原 logits 的 argmax，不屏蔽/改写 EOS logits；每步 B 个有效输入，不补新请求，最后终点探测 | 控制变量、完整时间序列。EOS 后续写属受控工作负载，不代表自然服务请求；保存首个 EOS 位置及 after_eos 标记 |
| B 自然 EOS（补充） | greedy；选择到 generation-config EOS 集合即结束该请求；下一步压缩输入及各层 KV 的 batch 维，保存 request_id 映射；不注入新请求 | 记录真实活跃量衰减；序列长度可不同，不能与 A 混合统计；压缩额外搬运开销不是业务固有延迟 |

B 模式：若 Prefill 选出 EOS，此请求没有 Decode 记录；若 step t 输出 EOS，step t 的输入非 EOS、这一步有效，下一步移除。该 EOS 本身不再喂回模型；若128输出上限内没有 EOS，则可按相同 terminal_probe 协议消费 y128。若 y128 已是 EOS，不做该请求的探测。全 batch 终止则停止，不产生假零负载后缀；存 stop_reason、首 EOS、实际 S 和 active_request_ids。固定模式若输入 Token ID 恰与 pad/eos 相同，它仍是有效生成 Token；有效性来自 mask/生命周期，不能用 token_id!=pad 判定。

## 6. Mixed 与六组 Batch 设计（Task 03 已冻结）

用户已确认百科/新闻/数学题解/代码各25%，已生成每域64条、共256条实际2048 Token输入。来源为 WikiText2 raw train、Wikinews en-20230728 train、GSM8K main train、MBPP full全部四split及原测试字段；固定commit、原文件hash、许可证、原始标识和逐span校验见 [工作负载包](../../experiments/router_trace_workload_v1/README.md) 与 [冻结配置](../../experiments/router_trace_workload_v1/frozen/dataset_config.json)。选择紧凑WikiText2；用文章开放许可明确的Wikinews替换候选CNN/DailyMail；MBPP原train题目+代码不足，采用原生四split及测试字段。这些调整有记录，比例未变。WikiText卡片许可版本表述不一致保留原始证据，不改写为无条件授权。

本地准备：固定 tokenizer revision；Base 模型使用原始文本续写，不自动套 chat template、不自动插 BOS。数学使用 question+answer，代码使用 text+code+test_setup_code+test_list+challenge_test_list（其目的为负载多样性，不评测答题准确率）。按种子 `20261130` 对稳定 source ID 排序后的文档洗牌；文本保留内容，仅统一约定的换行。每域形成非重叠 token 流，文档间加入明确固定分隔符并记录分隔符 token IDs；每 2048 Token 切一段，不足尾段弃用。长文可产生多段，但保存 parent document 和 segment offsets；跨文打包须在 prompt manifest 逐段记录来源。这样短数学/代码样本也能满足有效长度，不靠 padding 凑2048。需报告打包比例和来源偏差；若目标改为自然长请求，应另建 workload 版本。

每条输入保存精确 `input_ids`、有效 mask、tokenizer SHA、内容 SHA、源记录 ID/offset；实际长度断言2048。主实验等长无需 padding，mask 全1。异常/扩展路径使用左 padding、显式 mask 和由有效位置计算的 position_ids；padding 即使经过 MoE 计算，也不得加入有效负载。文档相关段在 bootstrap 时按 parent document 聚类，防止伪独立。

已冻结正式 M=256 个 Prompt，分4个 cohort，每 cohort64个（每域16个），cohort 内用固定种子洗牌。全部 B 使用相同四组 Prompt，按 cohort 内顺序分组；BS 较大时集合由相邻小组的并集组成。每组有独立 batch_id，step 总从1开始；跨 B 的 request occurrence ID 不同，但 prompt_id 相同，便于配对。下表一次 repeat；第二、三次独立进程重复完全相同 manifest 评估重现性，不能把相同输入重复当新增独立样本。

| BS | 每 cohort batch 数 | 全部 batch 数 | 每 batch S（固定模式） | 每层每步总 routed load |
|---:|---:|---:|---:|---:|
| 1 | 64 | 256 | 128 | 4 |
| 4 | 16 | 64 | 128 | 16 |
| 8 | 8 | 32 | 128 | 32 |
| 16 | 4 | 16 | 128 | 64 |
| 32 | 2 | 8 | 128 | 128 |
| 64 | 1 | 4 | 128 | 256 |

每 repeat 380 batch；三次1140 batch。Pilot 可先用 cohort0 的64个 Prompt（一次全六组共95 batch），但应先每B仅一个短 smoke。预算不足可先交付 M64 的独立小规模版本，明确 BS64 仅一个 batch，不能声称已完成 M256 正式统计。主矩阵保持六个B，不把分批运行的 BS32 叫 BS64。

固定 greedy、相同 Prompt 及各参数有助于比较；不同 B/kernel 可能因浮点误差导致 Token/路由分叉。记录生成 token IDs、首分叉点，不能保证跨 B 输出完全相同，也不把分叉隐藏成纯 batching 效应。可另做固定 token replay 的敏感性分析，但必须标 teacher-forced，不能替代真实 autoregressive 主实验。

## 7. 正确性验收

1. 单 batch 单 step：从 BS1、一个指定物理层打印实际输入 Token、4个不同 Expert ID、slot、执行 weight、dispatch witness；汇总全部60项，期望4个1和56个0。Shared 单独为1。不依赖具体 Expert ID 的预设答案。
2. 每活跃 `(request,step,layer)` 恰4个不同 routed Expert，slot={0,1,2,3}；Expert 范围合法、无重复 key，q_len=1、phase=decode。用 steps 表映射验证 active_batch_size，不能只信行内同名字段。
3. 每 `(batch,step,layer)` 的 `sum_e N=active_batch_size×4`，每项 `0≤N≤active_batch_size`；Shared load=active_batch_size。N由 raw 独立聚合与已保存 dense aggregate 逐元素精确相等，零值补齐至60行。
4. 24个真实 MoE层每步恰出现一次；固定模式每 batch 128步（其中1步 terminal probe），natural 根据 steps 表而非128硬断言。无 Prefill、padding、warmup、验证调用混入。
5. weight 有限、非负、≤1；不要求 top4 和=1。BF16舍入可影响理论和≤1的严格界，概率诊断在 pre-cast FP32 上做，执行 weight 检查留显式容差。
6. 微型随机 Qwen2MoeConfig（明确 synthetic）和 CPU 小输入上验证未适配/适配模型的 state_dict、logits、输出 Token 等价；有权重后在A100同一输入再次验证。固定环境期待相同 routed IDs；不一致则输出精确差异/near-tie 诊断并阻止正式采集，不盲目放宽整数容差。
7. 构造 Prefill末块q_len=1、pad=eos、t=128边界、提前EOS、零活跃、重复/遗漏行、writer截断、源版本不符等反例，validator 必须拒绝或按契约处理。测试失败就保留失败run，不能“修正”raw使其守恒。
8. 同配置新进程重跑，比较 canonical排序后的 Token/route/count 内容 hash，不比较含时间戳的 manifest 或 Parquet整文件字节。权重先检查精确相等，若存在数值差异另报误差；跨GPU/库版本不承诺逐位复现。

## 8. 统计与图表定义

对单一有效 `(batch,t,l)`，E=60、A=active_batch_size：`Z=Σ1[N_e=0]`，`U=E−Z`，`μ=A×K/E`，`V_expert=Σ(N_e−μ)^2/E`，`imbalance=max(N)/μ`（A=0不定义）。每 Expert 的时间均值/方差是在同一个 batch 的有效 t 上计算，不能与跨 Expert 方差混用。归一化负载 `p_e=N_e/(A×K)` 用于跨 B 比较，并同时报告原始 count；全专家平均由守恒式确定，本身不是算法收益。

- 零负载/活跃 Expert：按层、BS分别报告每步分布及 batch 内均值，再汇总独立batch；BS1的 Z=56 是基本 sanity check。
- 固定 Layer/Expert 的 temporal mean、population variance；相邻步 `Δ_e=N[t]−N[t−1]`、L1变化、活跃集合 Jaccard、零到非零翻转率。只在同 batch 相邻有效步计算；自然EOS同时给归一化变化，避免把B下降混为负载波动。
- 最大/均值比、每层count histogram、每层/每Expert平均负载，比较浅/深层及来源域。不给不同层同ID Expert假定语义对应关系。
- 图表：Expert×step heatmap（每个独立batch单独图）、含零桶的 load histogram、BS×layer 零负载均值/分位区间、固定Expert时间序列、跨层 violin/boxplot。图标题标明 B、cohort、batch、repeat、mode、terminal-probe处理。
- 固定模式主图 S128；同时给去除终点探测的 S127敏感性结果。EOS后的受控段单独标记；自然模式按有效步和 active-B分层。
- 汇总同时提供 batch-equal 和 active-token-weighted 统计，明确分母。置信区间以 cohort/parent-document/batch 聚类，不把128个相关step当128个独立样本；BS64只有4个batch，区间不稳定须如实标记。

## 9. 下一阶段回放接口

按 `(experiment,repeat,mode,batch,layer,expert)` 独立流回放，时间键为 step，绝不拼接不同batch成连续负载。每个batch重置调度器及初始驻留，或者另有明确连续服务/重置成本协议。当前 Trace 不包含硬件迁移、GPU/PIM服务时延或能耗。

采用 route-observed 协议时，在step t该层Router完成后公开本层 `N[t,l,:]` 再决策，因此不能将 Expert处理提前到Router之前；若研究要求在该步Router前预置，则只能公开截至t−1的历史。两种协议分别标记，不向在线API暴露未来t或后续层的route。离线最优/WFA对照可由独立评估器读取全序列，但不能泄漏给在线算法。

后续补充每 `(l,e)` 权重尺寸、初始GPU/PIM驻留、容量、共享带宽、排队、搬运能耗，以及GPU/PIM服务cost(load)校准，再将负载转换成内存/执行事件。Routed单专家BF16三矩阵逻辑大小为 `3×2048×1408×2=17,301,504 B=16.5 MiB`，不等于实际迁移总成本。真实GPU路由是外生工作负载假设；PIM数值精度改变hidden/route时须重新验证。不得把整算子实测耗时和已含访存的Ramulator延迟重复相加。

## 10. Task 03 验收与测量边界

两次离线重建14份冻结文件逐字节一致，256个不同Prompt内容hash；特殊Token数量0、padding0，全部input_ids及有效长度2048。六组共享同一Prompt池，不同repeat不洗牌；统计样本单元是原文/cohort/独立batch，不是重复次数。

fixed_active为受控忽略EOS停止工作负载，manifest的workload_semantics明确标记；after_eos标记首EOS之后的输入，首EOS本身不标after_eos。natural_eos立即移除已结束请求并压缩cache，不补新请求；active_batch_size来自当步活跃列表。Prefill独立，y1来自Prefill；127次正常Decode产生y2…y128，第128次仅消耗y128观测路由，不生成y129。

实际A100运行前仍必须通过 [Phase A–G](router_trace_execution_runbook.md)。三次完整运行预计56,623,104条routed raw、210,124,800条完整零负载聚合；这是真实配置组合计数而非已采集数据。当前未开发任何调度/预测/能耗算法。

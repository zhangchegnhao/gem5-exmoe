# A100 租赁配置与资源预算

> Task 03 更新（2026-11-30）：真实 Mixed 256×2048 输入和六组 Batch Manifest 已冻结，CPU 闭环及本地备份恢复已验收。当前可进入短时 A100 Pilot；完整 checkpoint、CUDA/显存/真实路由等价尚未验证。当前执行状态以 [Pilot 准入报告](a100_pilot_readiness_report.md) 为准。

状态：源码/配置推导，非A100实测；2026-11-30。依据[实验方案的固定来源与SHA256](router_trace_experiment_plan.md)。

**结论：完整六组BF16实验优先一张独占A100 80GB；40GB不能承载无offload的BS64。本地采集/输入/恢复已就绪，可以租赁短时Pilot；正式矩阵与长期租期仍须GPU验收后决定。** 单卡80GB仍需验证Prefill峰值，不能仅凭权重放得下就宣布可跑。

## 1. 权重、KV 与峰值计算

官方索引payload为28,631,568,384 B = 28.632 GB = **26.665 GiB**；模型API给出14,315,784,192个BF16参数。A2.7B表示激活规模，不能用2.7B×2估算所有驻留权重。checkpoint文件还有少量header；实际加载后检查dtype、共享参数及resident bytes。

该模型24层、16 KV heads、head_dim128；KV不是8头GQA。BF16 KV公式：

`KV_bytes = 2(K与V) × B × L24 × T × Hkv16 × D128 × 2 bytes`

主协议含128次Decode forward，最大T=2048+128=2176，每请求KV=0.3984375 GiB。标准生成128输出只有127次forward时T=2175；预算按更保守2176。

| BS | BF16 KV (GiB) | 权重+KV (GiB) | 40GB判断（尚未含临时量） |
|---:|---:|---:|---|
| 1 | 0.398 | 27.064 | 可作为最低smoke目标 |
| 4 | 1.594 | 28.259 | 原则可行，需峰值验证 |
| 8 | 3.188 | 29.853 | 原则可行，需峰值验证 |
| 16 | 6.375 | 33.040 | 较紧，依赖Prefill分块/后端 |
| 32 | 12.750 | 39.415 | 已接近整卡，缺运行余量，不作为承诺配置 |
| 64 | 25.500 | 52.165 | 单卡40GB不够 |

商品名40/80GB不作为精确可用字节数；现场读取 `torch.cuda.get_device_properties().total_memory` 和驱动空闲量，统一以bytes/GiB比较。不能把TokenStack模拟的60GiB系统配置当作商用A100显存。

必须计入峰值陷阱：

- 默认 `num_logits_to_keep=0` 会计算所有Prefill位置logits。B64×2048×151936×BF16约 **37.094 GiB**，FP32副本约74.188GiB。固定v4.46.3的CausalLM支持 `num_logits_to_keep=1`（源码1307、1367）；显式设置，确保 `output_attentions/hidden_states/router_logits=False`，不传labels。
- 一次完整Prefill的hidden约0.5GiB；one_hot expert mask为int64，B64×2048×4×60×8约240MiB；同时还有QKV、残差、MLP激活、topk/gather/index_add及allocator空间。
- 若attention回退到math，单层全长attention score的B64×16×2048²元素已约8GiB（BF16）或16GiB（FP32），可能还有softmax副本。必须验证SDPA的高效CUDA backend，不能默默回退后还沿用预算。
- DynamicCache按层append可瞬时保留旧/新张量，另计碎片、CUDA context/cuBLAS workspace、加载/转换临时内存。CPU staging也须纳入RAM预算。

建议全矩阵统一**Prefill chunk=256 Token**作为起始协议，保持逻辑B不变，显式传cache_position、attention_mask、position_ids、past_key_values；分8个chunk完成2048 Token，录制始终关闭。逐段因果mask必须允许当前chunk看全部过去、禁止看chunk内未来。不能简单令`is_causal=True`套错带前缀的非方阵mask；使用已验证的HF/SDPA路径。chunked与unchunked的小B结果须比较logits/route；改变chunk大小可能改变浮点路由，发生改变就生成新配置版本，不混合比较。

BF16 resident权重+KV约52.2GiB；建议为运行时/临时量预留额外8–16GiB，作为**工程预算而非实测**，计划总量约60–68GiB。B64能否落在此区间取决于实际后端和缓存实现。准入：最坏prompt和最大context下peak_reserved及驱动占用均保留至少10%物理显存余量，且没有自动offload；记录allocated/reserved/driver_used三个不同指标。80GB不通过时优先定位全logits、attention后端、缓存副本，再评估统一分块协议，不能偷偷改BF16/BS/Prompt长度。

## 2. 配置选择

| 档位 | GPU | CPU | 主机RAM | 可用SSD | 范围 |
|---|---|---|---|---|---|
| 最低可行小规模验证 | 1×完整A100 40GB | ≥8 vCPU | ≥64GiB | ≥150GB | B1/4/8 smoke与少量采集；B16条件性可行；不满足完整矩阵 |
| 完整矩阵最低建议 | 1×完整A100 80GB | ≥8–16 vCPU | ≥64GiB，流式/低峰值加载 | ≥200GB | 需提前prepared数据、低CPU写盘压力、现场峰值验收 |
| 推荐 | **1×独占A100 80GB** | **16 vCPU** | **128GiB** | **300GB NVMe**，可扩至500GB | 一机完成所有B，容纳加载、压缩、备份和重试 |
| 预算有限 | 按小时可续租80GB，数据/代码在CPU机预备 | 同上或最低完整配置 | ≥64GiB | ≥200GB | 先M64独立版本/Pilot，再决定M256；不提前锁长包 |

不默认多卡：80GB的权重/KV下界留有实现空间；多卡会引入partition/通信/backend差异，增加路由采集与可比性问题。只有80GB经正确内存优化仍无法满足目标且证据齐全时，才另立多卡方案。两张40GB不是无代价替代。CPU KV/权重offload或量化可另作受限预算实验，不能冒充本BF16全GPU主配置。

记录PCIe/SXM、实际显存、功耗/频率限制及独占状态；不使用MIG切片替代完整A100。CPU核数用于数据打包/Parquet写入和调度，16 vCPU不是“16个物理核”的保证，记录租用机拓扑。

## 3. 软件基线（CPU锁文件已验，CUDA overlay待现场验收）

| 组件 | 建议 |
|---|---|
| OS / Python | Ubuntu22.04，Python3.10；与本地兼容 |
| PyTorch / CUDA wheel | torch==2.5.1，cu121；延续现有算子工具API目标，单独虚拟环境 |
| 驱动 | 云平台提供支持CUDA12.1 runtime与A100的驱动；525.60.13是Linux CUDA12.x兼容下限参考，仍以wheel smoke为准，优先平台已验证驱动 |
| Transformers | **4.46.3**，本轮审查源码版本；不自动装latest |
| Accelerate / safetensors | 候选1.1.1 / 0.4.5；low_cpu_mem_usage与分片加载本地先验证 |
| tokenizer / hub | tokenizers0.20.3 / huggingface_hub0.26.2候选；模型与tokenizer都pin revision |
| 数据和分析 | datasets3.1.0、pyarrow18.1.0、numpy1.26.4、pandas2.2.3、matplotlib3.9.2候选 |
| Attention | `attn_implementation="sdpa"`；利用torch内置高效后端，不默认增加flash-attn编译依赖 |
| 执行 | eval/inference_mode，BF16，use_cache，num_logits_to_keep=1，无compile/quantization/offload |

上表保留早期候选说明；实际安装以 benchmarks/router_trace/requirements{,-cpu,-cuda}.lock 为唯一依据，不额外安装候选分析包。CPU独立环境已经pip check及微型模型测试；CUDA overlay尚未实卡安装。锁定版本但未冻结全部wheel文件hash，现场保留pip freeze与下载来源。用专门index安装torch wheel，其余包用普通包索引，不能把全部依赖都送到PyTorch专用index。无自定义CUDA编译时不强制安装完整nvcc toolkit。避免无关torchvision/audio等依赖引入导入冲突。模型加载使用safetensors和trust_remote_code=False，显式单GPU映射；禁止device_map=auto悄悄offload。

## 4. 磁盘与Trace空间

权重约28.63GB，HF缓存与复制导出可能占两份以上；建议模型+缓存/临时量预留60–90GB。环境/wheels 15–30GB，经过采样的Prompt文件很小，但数据集下载缓存预算10–30GB（按所选来源实测，不能全量拉取巨大语料）。日志、结果、重试及备份预留50–100GB，总量以200GB最低/300GB推荐安排。

M256每repeat：18,874,368 routed raw、70,041,600 dense aggregate；三次分别56,623,104与210,124,800行。NPZ uint8的load净payload每repeat70,041,600 B（66.797 MiB），三次210,124,800 B（200.391 MiB），不含轴/zip封装；旧uint32为4倍。实际两类synthetic分布的ZSTD测量：六BS每repeat routed raw约29.55–43.73 MB、dense aggregate约3.51–12.05 MB、压缩NPZ约1.23–9.61 MB；三次各乘3。这里是压缩场景示例，不是Qwen尺寸承诺或上下界，权重熵/请求ID等差异会改变结果；不含shared、辅助、audit、源码副本及失败attempt。详见 storage_estimate.json。保留Trace工作区30GiB与独立备份额外30GiB，现场按实测文件和CPU内存峰值调整。

M64的小规模版本一次repeat：4,718,592 raw和17,510,400 aggregate行。不要只按raw估空间而遗漏dense零行。

## 5. 下载与运行时间：先Pilot再承诺总时长

模型下载以28.63GB有效payload计算，`T_download=bytes/有效带宽`：

| 实际有效速度 | 理想payload时间 | 说明 |
|---:|---:|---|
| 20MB/s | 约24分钟 | 不含重试/服务端等待 |
| 50MB/s | 约10分钟 | 同上 |
| 100MB/s | 约5分钟 | 同上 |

带宽为十进制MB/s，100Mbps仅约12.5MB/s。实际按10–60分钟预留下载、校验，受网络影响可能更久；能在非GPU存储机预缓存就提前完成。不要下载.pt和safetensors两套权重。

付费Pilot建议预留 **45–90分钟**（环境和下载完成后）：先B1×4step、B1×128，再逐级各B一个短trace/完整context探针；最大的B通过后，每B至少一个128step batch，记录峰值、Prefill时间p_B、每步Decode时间分布d_B、writer/验证w_B及hook开销。若首小时仍未通过小B验收，停止扩展矩阵，把可本地修复的问题带回本地；不要持续付费调schema。

正式运行估算（秒）：令 `C_B=M/B`，`q_B=p_B+Σ_{t=1..128}d_(B,t)+w_B`，

`T_one_repeat = 256*q_1 + 64*q_4 + 32*q_8 + 16*q_16 + 8*q_32 + 4*q_64`。

可用Pilot中位和p95分别形成计划值/保守值，另留20–30%重试余量；一次q_B要含trace启用与写盘的实测墙钟，避免重复加已经包含的异步写盘耗时。初始加载只加一次，不按batch重复计。固定BS实验中不把不同B的tokens/s混成单一速度外推。

| 项目 | 时间预算/计算方式（非实测） |
|---|---|
| 环境检查/安装 | 已备wheel时15–45分钟；失败转本地处理 |
| 下载/校验 | 按上表；常规预留10–60分钟，网络差则扩展 |
| 模型加载 | 记录T_load；给工程排程5–20分钟窗口，非速度承诺 |
| Smoke/Pilot | 45–90分钟；包括逐级容量探针和正确性检查 |
| 六组正式实验 | T_one_repeat，用Pilot回填；当前无法负责任地给固定小时数 |
| 第二次完整重复 | 约T_one_repeat加新进程加载；若只重复子集则独立标记未完成完整repeat |
| 全量CPU验证/分析 | 初始预留15–60分钟，按磁盘吞吐校正；可导出后本地完成 |
| 数据导出/备份 | bytes/上传有效带宽+校验；初始15–60分钟窗口 |

GPU活跃小时=`模型GPU执行时间/3600`；计费实例小时还包含下载、安装、空闲和导出，二者分别报告。首轮只按可续租2–3小时Pilot窗口规划，网络慢另计，**这不是完整实验会在2–3小时内完成的承诺**。按实测公式决定是否续租；成本=`实例单价×计费小时+磁盘+外传`，供应商/单价未定，不虚构报价。

## 6. 租赁准入与未决事项

本地输入、依赖锁、采集/聚合、CPU测试和备份恢复已完成；准入证据见 [Task03报告](a100_pilot_readiness_report.md)。允许申请可续租的短时完整A10080GB Pilot，不代表BS64或正式矩阵通过。三次独立进程重复已冻结，预算为3*T_one_repeat加3次加载、验证/备份及余量。Phase F默认每B另做8次配对运行（1预热pair+3测量pair）再做一次正常产物运行，Pilot窗口必须按实际进度更新，不能承诺45–90分钟足够。

待配置：实际供应商/SKU/网络/单价、远端备份目标；待实测：CUDA兼容性、真实tap等价、chunk/SDPA、BS64显存、CPU写盘与完整GPU小时。建议启动前明确2–3小时初始预算上限，首小时小B仍失败就停止扩展；未经目标端hash/恢复验收不得销毁唯一数据盘。当前本地备份通过不能称云端备份完成。

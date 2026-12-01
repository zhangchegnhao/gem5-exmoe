# Router Trace 数据契约 v1

> Task 03 更新（2026-11-30）：真实 Mixed 256×2048 输入和六组 Batch Manifest 已冻结，CPU 闭环及本地备份恢复已验收。当前可进入短时 A100 Pilot；完整 checkpoint、CUDA/显存/真实路由等价尚未验证。当前执行状态以 [Pilot 准入报告](a100_pilot_readiness_report.md) 为准。

状态：Task 02 已实现 writer/aggregator/validator；Task 03 仅增加兼容的元数据及紧凑dtype，不重设计契约。模型、step、EOS规则见[实验方案](router_trace_experiment_plan.md)。所有正式文件必须携带 `schema_version="router-trace/1.0"`，不能复用算子微基准的整数版本号冒充同一种schema。

## 1. 标识和语义

- `experiment_id`：一次冻结配置的数据集，如 `qwen15moe-router-mixed-v1-20261130-001`；修改任何影响路由或采样的参数则用新ID。日期不代表已运行。
- `repeat_id`：独立运行重复，uint16，从0开始；相同数据重复不增加独立样本量。
- `mode`：枚举 `fixed_active` / `natural_eos`。不同mode隔离存放。
- `batch_id`：字符串，如 `b064-c003-g000`，在experiment+repeat+mode内唯一；不可用batch的文件行号当时间。
- `request_id`：一次请求出现的ID，在experiment+repeat+mode内唯一；`prompt_id`跨BS/重复稳定，二者通过requests表关联。
- `layer_id`：模型物理Transformer层号；`moe_layer_index`仅在元数据中映射为tensor第2轴。当前0…23，禁止运行程序写死。
- `decode_step`：uint32，1起，同batch各请求共享该模型forward步号。`token_position`为0起的有效序列位置；当前等长固定模式=`2048+decode_step−1`。
- `token_id`：**本次forward输入Token的词表ID**，可重复，不能作为记录主键。输出下一个Token放在tokens表的独立列。
- `active_batch_size`：此forward的有效输入请求数；不是最初BS，也不是填充后的张量行数。
- `expert_kind`：`routed`或`shared`；各自ID空间独立。当前shared ID=0，不能把它塞为routed Expert60。
- `route_origin`：正式值 `actual_dispatch`。`recomputed_logits`、`synthetic`只允许诊断/测试分区，不能导出为主实验。

整数张量 `N` 的新NPZ文件dtype为uint8（BS≤64且TopK唯一）；历史manifest没有load_tensor_dtype字段时默认uint32，概念上是非负整数；每batch独立 `[S,L,E]`。本模型E同构；未来不同层E不同必须升级schema或显式有效expert mask，不能把不存在的expert记为零负载。

## 2. 原始路由表 raw_routes

一行表示一个有效输入 Token 在一个 MoE Layer 上的一个实际 routed dispatch slot。Shared另存 `raw_shared`，使用相同身份列，`expert_kind=shared`、slot=null。

| 字段 | Arrow类型 | 约束/说明 |
|---|---|---|
| experiment_id | string/dictionary | 非空 |
| repeat_id、mode | uint16、string/dictionary | 非空 |
| batch_id、request_id | string/dictionary | 必须可关联清单 |
| decode_step | uint32 | ≥1，存在于steps表 |
| layer_id | uint16 | 属于实际MoE层集合 |
| token_id | uint32 | <vocab_size；为输入Token |
| token_position | uint32 | 与tokens/context一致 |
| expert_kind | string/dictionary | 此表为routed |
| expert_id | uint16 | 当前0…59；由manifest E校验 |
| route_slot | uint8 | 当前0…3，不是expert ID |
| routing_weight | float32 nullable | 执行BF16权重转存；缺失为null，非0；manifest声明weight_stage/dtype |
| active_batch_size | uint32 | 与steps表一致 |
| terminal_probe | bool | 是否额外终点forward |
| after_eos | bool | 当前输入是否在首个EOS输出之后；首个EOS本身false |
| forward_id | uint64 | 本run模型调用标识，可映射phase/验证重复调用 |

主键：`(experiment_id,repeat_id,mode,batch_id,decode_step,layer_id,request_id,expert_kind,route_slot)`；再检查每个Token的expert_id无重复。shared主键用shared expert_id替代slot。raw不写padding/已终止请求，当前step无法完成时不能把部分行视为有效提交。

Parquet物理分区列可由目录提供，但reader呈现的逻辑表必须包含所有身份列；小CSV导出必须显式写出。排序使用 batch、step、layer、request、slot，不能依赖并发writer的到达顺序。

## 3. 聚合表 expert_load

一行对应完整 `(batch,step,layer,routed expert)`，**每个有效step/layer必须有E行，包括0**。shared使用 `shared_load`，每层一行；它不参与TopK守恒式。

| 字段 | 类型 | 约束 |
|---|---|---|
| experiment_id、repeat_id、mode、batch_id | 同raw | 分区和内容一致 |
| decode_step、layer_id | uint32、uint16 | 同raw |
| expert_kind、expert_id | dictionary、uint16 | routed或shared，分别文件 |
| token_load | uint32 | routed≤active_B；shared=active_B |
| active_batch_size | uint32 | 来自独立steps表 |
| terminal_probe | bool | 与step一致 |

主键：上述身份列+step+layer+kind+expert。聚合按raw有效行计数，不按weight求和。先根据steps×实际layers×expert inventory建完整网格，再left-join计数并填0；缺失step/损坏文件不能当0。

可导出每batch一个 `load_tensor.npz`，包含 `load[S,L,E]`、`decode_steps[S]`、`layer_ids[L]`、`expert_ids[E]`、`active_batch_sizes[S]`、`terminal_probe[S]`。Parquet为权威来源，NPZ是可重建产物，内容必须逐元素一致。自然EOS结束后的step不存在，不能填0冒充真实零负载。

## 4. 辅助表与元数据

`steps.parquet`：每batch/step一行，字段包括forward_id、phase=decode、input_seq_len=1、initial_batch_size、active_batch_size、active_request_ids、cache_length_before/after、terminal_probe。可选计时用 `forward_wall_time_ns`（单调时钟耗时）或 `cuda_elapsed_ms`，单位必须在列名中，不把step当物理时间。Prefill用独立 `prefill_summary.json` 记录次数、chunk size、token数量和耗时，不存入raw_routes。

`tokens.parquet`：request/step的input_token_id、position、output_token_id(nullable)、is_terminal_probe、is_eos_output、after_eos。终点探测的output_token_id=null；y1由单独request记录中的prefill_first_output_token_id保存。可另存完整输出token列表，以便严格比较重复运行。

`requests.parquet`：request_id→prompt_id/source域/cohort/slot映射，初始BS、首个EOS输出位置、生成Token数量、实际Decode forward数、stop_reason（eos/length/failed）、是否采用终点探测。不以停止原因替代实际步骤表。

`prompts.parquet`：prompt_id、source repository/config/split/revision、源record IDs列表、每segment token offsets、分隔符、input_ids(list<uint32>)、attention_mask(list<uint8>)、有效Token数量、tokenizer revision、token-content SHA256。来源版权限制时可只发布允许分享的ID/处理方法，但内部保留复现所需快照及hash；无法恢复输入的数据不能标记完全可复现。

`manifest.json` 必须包含：

- schema_version、experiment_id、repeat_id、mode、status=`planned/running/failed/validated/exported`、UTC时间、显示时区Asia/Shanghai、完整argv及cwd。
- 模型repo/revision、config原文件/hash、index/hash、各权重shard hash（租赁后生成）、tokenizer文件hash；实际参数总量/dtype、模块类型、layer inventory和E/K/shared结构。
- Transformers版本、源码hash、adapter patch/hash；torch、CUDA runtime、driver、cuDNN、Python、全依赖lock、GPU SKU/显存bytes/PCIe或SXM/MIG/可见进程、代码commit及dirty diff/source snapshot。
- seed（Python/NumPy/torch/CUDA）、generation策略、EOS集合、是否忽略EOS、Prompt长度、输出budget、forward budget、terminal_probe协议、effective模型配置、attention backend、TF32/确定性选项、prefill chunk size、cache类型。
- Mixed版本、精确输入清单hash、cohort/batch划分hash；有效prompt数、实际完成batch数。
- route_origin、weight_stage=`post_cast_execution`、source_dtype=`bfloat16`、storage_dtype=`float32`、是否存在shared weights、trace buffer/write策略。
- 每文件的相对路径、row count、SHA256、最小/最大step、所含batch/layer范围，validation报告路径/hash；失败异常和最后已提交完整batch。
- GPU峰值allocated/reserved及驱动memory.used的各自口径、Prefill/Decode/trace-write时间；若未测则null，不能0填补。

## 5. 文件布局、提交与恢复

```text
experiments/router_trace/<experiment_id>/
  README.md
  config/experiment.json
  config/requirements.lock
  config/model/{config.json,generation_config.json,index.json}
  provenance/{source_manifest.json,adapter.patch,environment.json,commands.log}
  prompts/{prompts.parquet,prompt_manifest.json,batch_manifest.parquet}
  repeat-000/fixed_active/bs-064/b064-c003-g000/attempt-000/
    manifest.json
    logs/{run.log,error.log}
    traces/raw_routes/part-00000.parquet
    traces/raw_shared/part-00000.parquet
    traces/{steps.parquet,tokens.parquet,requests.parquet}
    stats/{expert_load.parquet,shared_load.parquet,load_tensor.npz}
    validation/{report.json,manual_step.csv,dispatch_witness.parquet}
    COMMITTED.json
  repeat-001/...
  analysis/{summary.parquet,summary.csv,figures/}
  export/{file_manifest.json,SHA256SUMS,backup_receipt.json}
```

以上保留逻辑布局；实际文件名以工具 artifacts.PATHS、每个 COMMITTED.json 和 manifest 为准，不能按草案目录猜测文件。模型权重用单独缓存目录，通常不放进结果备份包。run内不硬编码租用机绝对路径。

writer先写本attempt私有临时文件，关闭footer、校验row count和hash后原子发布；全部batch数据通过验证后才生成COMMITTED。崩溃后保留原attempt，读取器拒绝没有COMMITTED或hash不符的batch；以新attempt重跑该batch的Prefill+Decode。默认不从半截step恢复KV/RNG；除非未来实现并验证完整checkpoint。`COMMITTED`不代表可信硬件来源，仍需环境和源码溯源。

建议每part按8–32个完整step或16–64 MiB目标切分，由pilot决定，不为每expert建小文件。相邻batch不能共享连续step编号。只导出selected已验收attempt，其余失败attempt不参与统计但保留诊断证据。导出CSV限制单batch/单step，避免将大表全文展开。

## 6. 行数预算与validator契约

固定模式单batch：routed raw=`B×S×L×K`；aggregate=`S×L×E`；shared raw=`B×S×L`；shared aggregate=`S×L`。raw随B增大，dense aggregate不随B变小，零值行会使BS1的aggregate远多于raw。

M256、六个B、S128、L24、K4、E60、一次repeat：routed raw=18,874,368行；dense aggregate=70,041,600行；shared raw=4,718,592行；shared aggregate=1,167,360行。三次repeat各项×3。自然EOS按实际Σactive_B和steps表推导，不使用此固定行数。

validator按以下顺序拒绝：schema/version/来源不符 → manifest/hash不符 → 缺batch/step/layer → 重复键/越界/无效Token → Token层TopK不守恒 → aggregate缺零行或不一致 → terminal/EOS规则不一致。全通过才写 `validation.passed=true`；部分层通过不算整batch通过。全零step只在实际A=0且协议明确记录时有意义；本v1在全终止后直接停止，因此正式数据不包含A=0的Decode forward。

未来在线reader以step为单位释放记录。完整文件即使已经在磁盘上，也不能给在线调度器暴露未来行、全序列均值或未来冷热标签。schema的时间索引只表达观测顺序；转换为Ramulator地址、请求大小及时间需要单独接口版本。

## 7. Task 03 已实现的兼容补充

- Parquet token_load仍uint32；NPZ的load_tensor_dtype在manifest中为uint8。单专家≤active_B≤64所以无损，写入前检查范围；总量可能256，求和必须用uint64/更宽整数。旧uint32产物仍可校验。NPZ含experiment_id/repeat_id/mode/batch_id、decode_steps、layer_ids（轴索引对应manifest.inventory的moe_layer_index）、expert_ids、active_batch_sizes、terminal_probe；读取不丢时间/物理层边界。
- 输入使用实际prompt_manifest.json（非未实现的prompts.parquet）；记录每条input_ids、attention_mask、token_length、token_sha256、source与provenance各span。六份JSON Batch Manifest含prompt_ids/indices、repeat_id、batch_id、全局batch_uid；runner从同一固定输入及config确定性重建并验证计划。
- repeat_policy=same_prompt_order_deterministic_replay；repeat_execution区分separate_process和single_process_matrix。正式启动器用--repeat-id启动三个独立进程，Prompt排列相同，不作为新增独立样本。
- workload_semantics为controlled_fixed_batch_ignore_eos或natural_eos_no_replenishment；first_eos_position、after_eos和终点标记保留。末次探测output_token_id=null；自然EOS可能没有末次探测，按实际steps解释。
- timings含prefill_and_first_sample_wall_ns、decode_and_sampling_wall_ns、trace_materialize_wall_ns，perf_counter_ns并在CUDA阶段边界同步。逐step forward_wall_time_ns包含采样/主机操作，终点不逐步同步，不能解释为CUDA核纯耗时。artifact_write_wall_ns包含Parquet/NPZ/小CSV等写入，aggregation_validation_wall_ns是首次聚合校验，均不含后续重新读取/hash/提交。
- --measure-overhead的overhead.json含一对预热、三对交替次序原生关闭/启用Trace耗时及生成Token一致性；包含adapter设置/采样/物化、排除磁盘写入，是采集路径整体开销，不声称精确独立GPU kernel开销。
- memory为PyTorch峰值allocated/reserved、batch结束driver free；nvidia-smi每200ms记录的是驱动占用采样峰值下界，不能声称连续瞬时峰值。失败manifest记录failure_type/oom/failure_memory，error.log保留回溯。模型加载前失败可能只有run级error.log而没有batch manifest。

正式schema标识仍router-trace/1.0，冻结工作负载配置另为router-workload/1.0。数据规模与压缩估算见工作负载reports/storage_estimate.json；压缩测量使用synthetic分布，仅估算，不是实际Qwen结果。

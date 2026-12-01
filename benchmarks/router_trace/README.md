# Router Trace 本地闭环与 A100 执行工具

实现依据：`docs/experiments/` 五份规格。入口从仓库根（或源码分发包根）运行 `python -m benchmarks.router_trace.cli`。本工具不需要gem5、AttAcc或Ramulator运行时；只复用 `benchmarks/a100/common.py` 的纯函数和 `collect_env.py`，不改动它们。

**真实模型路径只加载用户提供的本地snapshot，不自动下载权重。CPU Mock是随机权重的缩小版真实HF Qwen2MoE类；不是完整Qwen checkpoint验证或A100测量。**

## 1. 已实现内容

| 模块 | 功能 |
|---|---|
| `adapter.py` | 锁定Transformers4.46.3及完整modeling文件SHA256，从安装源码生成只增加两条observer调用的实例forward；恢复原方法，不修改site-packages |
| `collector.py` | 实际selected_experts和post-cast执行weight；共享专家输入hook；可选实际where映射及expert输入行数审计；有界GPU缓冲，batch末批量转CPU |
| `decode.py` | chunked Prefill、末Token logits、greedy、fixed/natural EOS、DynamicCache压缩、padding/有效position、127/128forward及终点探测 |
| `artifacts.py` | typed Parquet、全零专家聚合、物理层映射、NPZ、独立validator、文件hash/提交标记、单batch Expert序列回放 |
| `inputs.py` / `prepare_prompts.py` | 配置/精确Token清单校验、六组B确定性划分；从本地带溯源JSONL生成四域等量、2048token Mixed输入 |
| `models.py` / `server.py` | CPU Mock；真实模型BF16单GPU离线加载；结构/权重索引/shard header/hash/Tokenizer检查；CUDA/SDPA检查；备份校验 |
| `pilot.py` | BS1真实模型smoke前，原始forward与开启tap的全程末Token logits/输出序列精确比较；失败停止 |
| `cli.py` / `package.py` / `bootstrap.sh` | 配置驱动执行、日志、dry-run、完整batch恢复、分发和独立环境安装 |

真实源码修改位置等价于v4.46.3的684行之后（权重cast完成）与697行之后（实际dispatch的where结果）。`adapter.patch`随每batch保存。没有替换softmax/topk/归一化/矩阵运算。Shared权重未记录，显式null；Shared负载来自实际shared FFN输入hook，不混入routed E维。

## 2. 安装与本地运行

现有本地环境：`.venvs/router-trace/`。其他机器建立新环境：

```bash
bash benchmarks/router_trace/bootstrap.sh cpu /tmp/router-trace-cpu-env
```

此脚本拒绝覆盖既有venv。`requirements.lock`锁定共同传递依赖；`requirements-cpu.lock`固定torch2.5.1+cpu；`requirements-cuda.lock`固定torch2.5.1+cu121及CUDA依赖。CPU环境通过pip check；CUDA overlay按官方wheel依赖元数据构造，尚未在A100安装运行。锁文件固定版本但不含全部wheel SHA，执行环境的pip freeze和源码hash另存。Python目标3.10/Linux x86_64。

```bash
export HF_HOME=/tmp/router-trace-hf
PYTHONDONTWRITEBYTECODE=1 .venvs/router-trace/bin/python -m unittest discover -s benchmarks/router_trace/tests -v
.venvs/router-trace/bin/python -m benchmarks.router_trace.cli run \
  --config benchmarks/router_trace/configs/mock.json \
  --prompts benchmarks/router_trace/configs/mock_prompts.json \
  --out /tmp/router-mock-new
.venvs/router-trace/bin/python -m benchmarks.router_trace.cli validate /tmp/router-mock-new
```

Mock默认3层/8专家/Top4、4个Prompt、BS1和4、6个输出+终点探测，总5个独立batch。包含左padding；生成来源明确synthetic。特殊EOS使用单测中的可控sampler，不在CLI正式路径注入预定未来Token。

## 3. 输入清单

`--prompts`为JSON，见 `configs/mock_prompts.json` 的字段结构。真实模式必须标非synthetic、固定模型/Tokenizer revision及其文件SHA、每Prompt恰2048有效Token、来源/分段记录、cohort_id和内容hash。`--config`中的dataset_id必须匹配，防止把别的数据集错误贴成Mixed。真实模式不接受padding凑长度；Decode通用状态机支持左padding以便独立验证。

准备自己的四域JSONL，每行包含 `id,text,source,source_revision,license`。每个域的source名称需固定；在本地核验许可和真实dataset revision，不填虚构值。Tokenizer目录需固定模型config、generation_config、tokenizer_config及Tokenizer文件；若不是以revision命名的HF snapshot目录，额外提供 `snapshot_provenance.json`：

```json
{"model_id":"Qwen/Qwen1.5-MoE-A2.7B","revision":"1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"}
```

```bash
.venvs/router-trace/bin/python -m benchmarks.router_trace.prepare_prompts \
  --corpus /data/mixed-source.jsonl --tokenizer-dir /data/qwen-tokenizer-snapshot \
  --dataset-id mixed-v1 --per-source 64 --out /data/mixed-prompts-v1.json
```

只读本地文件，不下载模型/数据集；按源独立洗牌打包、分隔符为固定Tokenizer编码的双换行，保存各段ID/offset，不足报错。默认256条、4个cohort、每cohort各域16条。以上为自定义语料接口示例；Task03正式输入已在 experiments/router_trace_workload_v1/frozen 冻结，使用文末入口。与此前完整方案一致，构建输入本身在收费GPU租赁前完成。

## 4. 云上执行（命令已实现，本轮未执行）

先复制源码包和输入清单，准备完整固定revision的safetensors snapshot；下载权重由用户在云端单独完成。下面假设目录 `/data/qwen-snapshot`，输出 `/data/router-runs`，均按实际路径替换。

```bash
bash benchmarks/router_trace/bootstrap.sh cuda /data/router-venv
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/data/hf-cache
/data/router-venv/bin/python -m benchmarks.router_trace.cli check-env \
  --require-cuda --out /data/router-env.json
/data/router-venv/bin/python -m benchmarks.router_trace.cli check-model \
  --model-dir /data/qwen-snapshot --load --out /data/router-model-check.json
```

环境检查要求完整A10080GB、一个可见GPU、BF16、cu121、真实CUDA/高效SDPA调用成功。返回非零时保存诊断，不自动更换版本/后端。模型检查读取index和所有shard header与SHA、Tokenizer，`--load`才加载完整权重；不带`--load`可只检查文件。`--tokenizer-only`跳过weights，仅供租赁前Tokenizer准备。

依序执行：

```bash
# 1. BS1 × 4输出/4forward；先执行原始/tap数值等价gate，再采集audit Trace
/data/router-venv/bin/python -m benchmarks.router_trace.cli run \
  --config benchmarks/router_trace/configs/qwen_smoke.json \
  --prompts /data/mixed-prompts-v1.json --model-dir /data/qwen-snapshot \
  --out /data/router-runs/smoke-001

# 2. 每B一个2048+128全长batch，1→4→8→16→32→64，逐级验证显存与Trace
/data/router-venv/bin/python -m benchmarks.router_trace.cli run \
  --config benchmarks/router_trace/configs/qwen_capacity_pilot.json \
  --prompts /data/mixed-prompts-v1.json --model-dir /data/qwen-snapshot \
  --out /data/router-runs/capacity-001

# 3. 通过Pilot后才运行正式六组，默认两次repeat；256输入时共760batch
/data/router-venv/bin/python -m benchmarks.router_trace.cli run \
  --config benchmarks/router_trace/configs/qwen_full.json \
  --prompts /data/mixed-prompts-v1.json --model-dir /data/qwen-snapshot \
  --out /data/router-runs/full-001
```

`qwen_bs64_stress.json`提供单独B64全长压力测试，只在小B已通过后用；不作为首次启动配置。前述三阶段人工顺序是准入要求，CLI不会自动启动下一阶段。正式运行强制高效SDPA（不允许math静默回退）、模型全BF16 cuda:0、`num_logits_to_keep=1`、Prefill chunk256；检查allocated/reserved及batch结束driver free。**未持续采样driver_used峰值**，A100 Pilot仍需独立telemetry/Nsight确认，不能把batch末free当整个运行最小free。

自然EOS使用新配置文件及新experiment_id，将 `decode.mode` 设为 `natural_eos`；不开启补新请求。标准生成128输出只记录127forward则设 `terminal_probe=false`；保持true时第128次forward只消费y128、不采样y129。`trace_enabled=false`可做不记录的对照，仍执行生成和边界校验，产物标 `generation_only_trace_disabled`，不能通过真实Trace验收。

正式运行前可加 `--dry-run` 生成plan，不导入torch/Transformers、不加载权重。dry-run需要有效输入清单，输出使用独立目录，不能拿计划目录直接当正式run目录。

## 5. 输出、回放、恢复与备份

每batch独立路径：`repeat-000/fixed_active/bs-004/b004-c000-g000/attempt-000/`。

- `traces/raw_routes/part-00000.parquet`：Token→实际routed Expert/weight。
- `traces/raw_shared/part-00000.parquet`：Shared独立记录。
- `traces/steps.parquet,tokens.parquet,requests.parquet`：活跃请求、输入/输出Token和生命周期。
- `stats/expert_load.parquet,shared_load.parquet,load_tensor.npz`：包括零值的负载，NPZ同时保存物理layer、step、active_B、terminal标记与batch/repeat身份。
- `validation/report.json,raw_step1.csv,aggregate_step1.csv,dispatch_witness.parquet`：校验和审计（witness仅audit=true有记录）。
- `manifest.json,adapter.patch,prefill_summary.json,COMMITTED.json`：来源、边界与文件校验和。

`run.log`自动记录每batch启动/验收，失败产生error.log并保留现场。只有完整batch通过内存语义检查、写盘、重新读取校验后才提交COMMITTED；所有计划batch验证后写COMPLETED。raw GPU缓冲按batch有界，落盘时按batch转换成CPU行列表；没有异步writer，牺牲吞吐简化正确性。大B真实Trace的CPU峰值/写盘开销需Pilot测量；不会每Token/Expert同步GPU。

```bash
# 中断后使用原命令加--resume：只重跑未提交batch，保留failed attempt
/data/router-venv/bin/python -m benchmarks.router_trace.cli run \
  --config benchmarks/router_trace/configs/qwen_full.json \
  --prompts /data/mixed-prompts-v1.json --model-dir /data/qwen-snapshot \
  --out /data/router-runs/full-001 --resume

/data/router-venv/bin/python -m benchmarks.router_trace.cli validate \
  /data/router-runs/full-001 --require-checkpoint

/data/router-venv/bin/python -m benchmarks.router_trace.cli replay \
  /data/router-runs/full-001/repeat-000/fixed_active/bs-004/b004-c000-g000/attempt-000 \
  --layer 0 --expert 0 --out /data/expert-l0-e0.json

/data/router-venv/bin/python -m benchmarks.router_trace.cli backup \
  /data/router-runs/full-001 /mnt/backup/router-full-001
```

恢复严格核对config、输入和源码hash；修改代码/依赖lock后必须用新run，不能与旧样本混合。损坏COMMITTED会拒绝，不自动覆盖。备份到**新的本地/挂载目录**，拒绝源目录内目标及symlink，逐文件hash并在目标重新验证；不自动上传云对象存储、不删除源盘。先停止writer，确认独立备份恢复通过后再手工释放资源。单批恢复不保存中途KV/RNG状态。

源码分发包含实际复用的A100工具模块：

```bash
python3 -m benchmarks.router_trace.package --out /tmp/router-trace-source-new.tar.gz
```

解包后从包根运行相同模块命令。CPU示例/测试结果及尚待验证项见 [VALIDATION.md](VALIDATION.md)。

## 6. A100 Pilot仍必须验证

1. 真实权重来源/Tokenizer与Prompt清单一致；24层/60专家/Top4/shared1、BF16参数总量；本地源码hash与已审查版本一致。
2. BS1原始/tap全程logits与输出完全相同，实际dispatch witness/input counts匹配。CPU Mock通过不能替代此项。
3. chunked Prefill掩码/cache正确；与不分块小B对比；全部forward输出仅最后位置logits。不同chunk/kernel可能改变路由，禁止静默修改协议。
4. 逐B运行到真实64请求、2048+128上下文；最坏allocated/reserved/driver-used峰值留10%余量；无offload、无math attention回退。
5. 自然EOS/请求压缩在CUDA正确；重复进程route/count重现；近tie差异须定位并报告。
6. measured p_B/d_B、Trace开销、CPU写盘峰值、磁盘bytes/row；按实测决定完整矩阵预算，不拿CPU测试时长外推。
7. 真实小batch结果备份/恢复通过；有明确Mixed来源/许可/固定revision的正式输入。

**租赁状态：本地软件闭环已建立；真实Mixed/Tokenizer输入清单尚未提供，CUDA依赖与完整模型尚未验收。完成输入准备、分发环境确认后可进入短时A100 Pilot，当前不能声称已满足正式六组实验准入。**

## Task 03 冻结输入与 Pilot

已冻结真实 Mixed 256×2048 输入、六组分组与三次相同顺序重复。实际数据、许可证和重建说明见
[工作负载包](../../experiments/router_trace_workload_v1/README.md)，当前云上执行命令见
[执行手册](../../docs/experiments/router_trace_execution_runbook.md)。旧示例的占位输入路径不作为正式输入。

新增 `run --repeat-id 0|1|2`：每次进程只执行指定 repeat，保持全配置及输入 hash；独立目录内可以 `--resume`。
默认不传时仍为单进程矩阵，manifest 明确记录 `repeat_execution`。
新增 `--measure-overhead` 仅供 Pilot：一个预热配对加三个交替顺序 trace-off/on 配对，校验输出 Token 一致，记录同步阶段墙钟和 allocator 峰值；不用于正式 full 配置。
写盘与聚合校验耗时分别写入 manifest，单位 ns；写盘计时不含随后重新读取校验、文件 hash 和提交。

新 NPZ `load` 使用 uint8（每专家≤64），Parquet `token_load` 保持 uint32；旧 manifest 无 dtype 字段时按 uint32 读取。
宽类型求和验证 Top-4 总量，不能用 uint8 累加。身份、物理层、step、终点探测等轴保持不变。
固定模式显式 `controlled_fixed_batch_ignore_eos`，自然模式 `natural_eos_no_replenishment`，二者不能混合统计。

## Task 04 Pilot诊断补充

`reference.py`仅在等价诊断中读取未修改原始forward的局部变量并注册独立观察hook，不参与性能采样。严格比较实际路由索引、执行权重、dispatch输入/输出和logits，而非仅比较文本。
Manifest增加逐调用forward_types、normal_decode/terminal_probe分开计时、memory_phases、model_parameter_bytes和final_kv_cache_bytes；GPU→CPU批量转换时间包含concat/转换/list，另列CPU行构造时间，不称纯PCIe传输延迟。
CLI `replay` 默认排除终点Probe，需包含时显式传 `--include-terminal-probe`；历史Python API保持兼容默认，在线使用显式 `include_terminal_probe=False`。
Task04只允许每BS一个短正确性batch、一个完整128输出容量batch及指定开销诊断；不执行full配置或1140batch正式矩阵。

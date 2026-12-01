# 实际执行记录

工作目录 `/home/ubuntu22/gem5`。所有新增文件在本次独立实验目录，未修改已存在的源代码、配置、实验结果或依赖。

## 盘点

```bash
pwd
git status --short
git branch --show-current
git log -1 --format='%H %s'
cat AGENTS.md
cat gem5-build-info.txt
git -C gem5-src describe --tags --always
git -C gem5-src status --short
ls -l gem5-src/build/X86/gem5.opt
df -h . /tmp
```

版本与环境保存于 `environment.json`。系统 Python 缺少 torch，但既有 `.venvs/router-trace` 可用。
检查既有路由实验记录后采用相同模型 revision 与 Transformers 版本。

## 下载

官方 API：

```bash
curl -fsSL --max-time 30 'https://huggingface.co/api/models/Qwen/Qwen1.5-MoE-A2.7B/revision/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9?blobs=true' -o experiments/qwen_moe_hardware_spec_20261201/sources/model_api.json
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch.py
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch_chunks.py
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch_chunks.py --host https://huggingface.co --workers 64
```

以上完整下载先后因速度缓慢主动停止；仅停止本任务的下载父进程及其 curl 子进程。
没有完整分片通过 SHA256，不以这些部分文件作报告依据。片段保留于被本地 .gitignore 排除的 `weights/`。

最终采用：

```bash
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/fetch_ranges.py > experiments/qwen_moe_hardware_spec_20261201/logs/download_ranges.log 2>&1
```

成功取回8个完整文件头和14张完整张量载荷。逐请求HTTP 206/Content-Range/总文件大小和本地长度核对。
响应文件只保留稳定的 Content-Range，已移除短期签名重定向 URL。
官方预期 LFS SHA256仅记录；本次未完成完整文件核验。config/index/LICENSE/README 通过官方 Git blob SHA1核对。

## 测试与生成

```bash
python3 -m unittest discover -s experiments/qwen_moe_hardware_spec_20261201/tests -v > experiments/qwen_moe_hardware_spec_20261201/logs/unit_tests.log 2>&1
python3 -m compileall -q experiments/qwen_moe_hardware_spec_20261201/scripts
HF_HOME=/tmp/qwen-hardware-hf .venvs/router-trace/bin/python experiments/qwen_moe_hardware_spec_20261201/scripts/extract.py --range-evidence --output experiments/qwen_moe_hardware_spec_20261201/results/full-v1 > experiments/qwen_moe_hardware_spec_20261201/logs/extraction.log 2>&1
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/validate_results.py experiments/qwen_moe_hardware_spec_20261201/results/full-v1 > experiments/qwen_moe_hardware_spec_20261201/logs/acceptance.json
HF_HOME=/tmp/qwen-hardware-hf .venvs/router-trace/bin/python experiments/qwen_moe_hardware_spec_20261201/scripts/extract.py --range-evidence --output experiments/qwen_moe_hardware_spec_20261201/results/verified-v2 > experiments/qwen_moe_hardware_spec_20261201/logs/extraction_verified.log 2>&1
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/validate_results.py experiments/qwen_moe_hardware_spec_20261201/results/verified-v2 > experiments/qwen_moe_hardware_spec_20261201/logs/acceptance_verified.json
```

9项单元测试通过；完整结构验收通过：4659个描述符、24层、1464个专家、4392张专家矩阵；
16个真实权重FFN case（BF16/FP32、B=1/3）通过公式逐位比较，另有实际Router/Shared gate dtype检查。
未执行完整MoE聚合、CUDA、端到端推理或性能仿真。

## 重复执行验证

```bash
HF_HOME=/tmp/qwen-hardware-hf .venvs/router-trace/bin/python experiments/qwen_moe_hardware_spec_20261201/scripts/extract.py --range-evidence --output experiments/qwen_moe_hardware_spec_20261201/results/reproduction-check > experiments/qwen_moe_hardware_spec_20261201/logs/reproduction.log 2>&1
```

重复输出与正式v2逐文件SHA256比较，结果记录于 `reproduction_comparison.json`。

最终v3只修正了FFN JSON的源码相对路径并明确路径基准，运行：

```bash
HF_HOME=/tmp/qwen-hardware-hf .venvs/router-trace/bin/python experiments/qwen_moe_hardware_spec_20261201/scripts/extract.py --range-evidence --output experiments/qwen_moe_hardware_spec_20261201/results/final-v3 > experiments/qwen_moe_hardware_spec_20261201/logs/extraction_final.log 2>&1
python3 experiments/qwen_moe_hardware_spec_20261201/scripts/validate_results.py experiments/qwen_moe_hardware_spec_20261201/results/final-v3 > experiments/qwen_moe_hardware_spec_20261201/logs/acceptance_final.json
```

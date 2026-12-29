# A2 上的 PCP C2 元数据实验

**两阶段模型复测**请直接阅读 [A2 专项复测执行单](A2_FOLLOWUP.txt)。先在单机八卡验证精度和输出一致性，再用双机 1P1D 排查 16K 吞吐变化。以下微基准独立运行，无需重复执行。

对比 DeepSeek V4.1 Prefill 期间两种 C2 元数据构建方式。实验使用合成输入，无需模型权重，也无需替换已安装的推理代码。

在新的空目录解压本分支的 ZIP，或在 Linux 上只读下载这个独立测试分支。进入 `A2_tests` 后先检查文件。

```bash
sha256sum -c SHA256SUMS
export PYTHONDONTWRITEBYTECODE=1
npu-smi info
```

核对设备空闲和使用权限。单卡命令中的 0 是进程内可见的设备序号。

```bash
python -B run.py --device npu --index 0 --out results/one.json
python -B report.py results/one.json
```

若有独占的八卡 A2 机器和可用的 HCCL，可再执行下列命令。

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 run.py --device npu --out results/eight.json
python -B report.py results/one.json results/eight.json
```

八卡测试模拟两组 PCP4 输入，仅测量元数据构建耗时。模型 TTFT、吞吐量和精度需要另行验证。

请阅读 [实验说明](A2_tests/METHODS.md) 和 [执行步骤](A2_tests/GPT_A2.txt)。所有报告只在本地生成，测试无需登录凭证。

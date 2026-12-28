# DeepSeek-Coder 1.3B Base 单轮训练与 HumanEval-Decompile

**建议下一轮采用 Liger + BF16 工作权重 + FP32 主权重。** 本次 Liger 的原始分数和复测分数均最高，峰值分配显存比原生 Master 低 10.22 GiB。与原生 Master 相比，Liger 仅快 1.2%，多通过 2 条。单个种子和两块卡的速度差异都限制了结论。

## 训练和评测结果

每个优化级别 164 条，表中 O0 到 O3 是首次通过数。总分为首次通过数除以 656。复测只保留首次通过且额外三次均正常完成测试的样本。

| 方案 | O0 | O1 | O2 | O3 | 首次通过 | pass@1 | 复测通过 | 分钟 | token/s | 峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Liger + Master | 82 | 44 | 43 | 43 | 212 | 32.32% | 209 | 103.68 | 22,904 | 46.41 |
| PyTorch AMP | 86 | 41 | 43 | 41 | 211 | 32.16% | 207 | 117.97 | 20,128 | 66.63 |
| PyTorch Master | 85 | 43 | 48 | 34 | 210 | 32.01% | 207 | 104.90 | 22,636 | 56.63 |
| Accelerate | 85 | 41 | 40 | 43 | 209 | 31.86% | 204 | 120.87 | 19,645 | 68.63 |
| ColossalAI ZeRO-2 | 84 | 35 | 43 | 41 | 203 | 30.95% | 199 | 118.19 | 20,092 | 64.24 |
| DeepSpeed Stage 0 | 82 | 36 | 39 | 44 | 201 | 30.64% | 197 | 116.51 | 20,380 | 56.68 |

首次测试中 Liger 独有 30 条通过，原生 AMP 独有 29 条。按 164 道题配对重采样 10,000 次，每题的四个优化级别一起抽取，Liger 减 AMP 的分差为 +0.15 个百分点，95% 区间为 −2.44 到 +2.74 个百分点。Liger 与其余每组的首次分差区间均覆盖零。这项统计没有估计训练种子的波动。

首次测试采用编译和运行退出码。复测增加了 GCC cleanup 标记，要求测试 main 正常返回或执行到结尾，排除生成函数调用 exit(0) 提前结束测试的情况。复测会改变局部变量布局，也可能揭示未初始化指针、越界读取等问题，结果另列。受影响的题号有 7、35、88、129。164 个参考实现均通过带标记的自检。通过有限用例不能保证完整语义等价。

## 实验设置

- 每组从同一本地基础模型开始，单卡全参数训练 1 epoch，种子 42。213,642 对样本，142,474,583 个非填充 token，29,292,937 个目标 token。逐步核对 6,677 次更新的输入和监督 token 计数全部一致。
- 有效批量 32，最后一组 10 条。微批最多 8 条、16,384 个含填充 token，单条上限 4,096。损失按本次更新目标 token 总数归一。fused AdamW，峰值学习率 2e-5，预热 200 步后余弦衰减到 2e-6，betas 为 0.9 和 0.95，权重衰减 0.1，梯度裁剪 1.0。
- 两块 RTX PRO 6000 Blackwell，每任务仅使用一块。GPU 0 依次运行 ColossalAI、Master、AMP、DeepSpeed，GPU 1 依次运行 Liger、Accelerate。计时包含训练循环与每 1,500 步写入的恢复检查点，不含模型加载、最终导出和评测。显存取 PyTorch 分配峰值，包含缓存的驱动读数可能更大。并发、温度、写盘速度、底层版本等均会影响实际耗时。
- ColossalAI 0.6.0 使用 .venv 的 PyTorch 2.8.0+cu128。两种原生实现使用 .venv-torch 的 PyTorch 2.16.0+cu132。新增三组使用 .venv-extra 的相同 PyTorch 2.16.0+cu132，版本为 Liger Kernel 0.8.7、Accelerate 1.16.0 和 DeepSpeed 0.20.4。Liger 替换 RMSNorm、RoPE 和 SwiGLU，保留共享损失。Accelerate 采用 BF16 AMP，DeepSpeed 使用 BF16 权重和 FP32 主权重。各组使用 Transformers 5.17.0。
- 全部模型统一在 .venv 上加载为 BF16。使用本地 GCC HumanEval-Decompile，按汇编长度排序，左填充，批量 24，贪心解码，最多生成 1,024 个 token。固定标准库头文件，GCC gnu11 编译，隔离执行。数据去重和预处理见 [README](../README.md)。

## 产物和复现

[完整统计和配对区间](base-full.json) · [逐题状态](base-full-cases.csv) · [模型及预测摘要](base-full.sha256)

从仓库根目录运行。模型及预测保存在 runs/full/ 下对应名称的目录中，权重文件为 model.safetensors，恢复用 resume.pt 停留在第 6,000 步。全量训练已经结束。调度脚本检测到 metrics.json 和 scores.json 会复用完成结果。复测可能改变含未定义行为样本的状态，重新运行时请先另存此前的审计文件。

```bash
# 在已具备训练数据、缓存、上游 loader 和三个虚拟环境的工作区执行
python3 -m experiments.frameworks.full_compare --gpu 0 --jobs colossal master torch deepspeed
python3 -m experiments.frameworks.full_compare --gpu 1 --jobs liger accelerate
sha256sum -c results/base-full.sha256
# 需要重新审计和汇总时执行
python3 -m experiments.frameworks.audit
python3 -m experiments.frameworks.report_full
```

三个环境的依赖分别锁定在 requirements-gpu.txt、requirements-native.txt 和 requirements-extra.txt。创建环境时使用 Python 3.12 和 uv pip install -r 对应文件。

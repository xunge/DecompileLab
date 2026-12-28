# 八模型评测与 6.7B、7B 全量对照

以下为历史并行调度方案。当前推荐使用 [README](../README.md) 中的串行全量训练命令。原控制进程在 tmux 会话 `after-scale` 中运行。它在本机读取导出结果，独立于聊天窗口。入口为 `.venv-extra/bin/python -u -m experiments.full_tuning.after_scale`，工作目录为 decompile。通过进程锁排除重复执行。

1. GPU 1 先评测 ds67、ds13、q05、q15、q3、q7、q14。首个 ds67 由 early-eval 启动，after-scale 复用其结果。后续跳过已完成的评测。
2. 七份结果均覆盖 656 条后，写入 runs/scale/comparison.json，GPU 1 随即排入 ds67-full，不等 q32。
3. GPU 0 完成 q32 后在本卡补评 q32，等其余七份结果齐全后启动 q7-full。每个任务单卡运行，独立等待连续空闲 30 秒。
4. 两份全量权重都完成后再评测这两组，最终汇总覆盖十组，包括与对应 LoRA 的配对比较。旧的整体阶段文件表示 GPU 1 的进度，GPU 0 的进度请结合 q32、q7-full 日志查看。

## 训练

沿用种子 42、训练集、提示、目标 token 平均交叉熵、有效批量 32、单轮、峰值学习率 2e-5、200 步预热和余弦衰减，AdamW 的 betas 为 (0.9, 0.95)，weight decay 为 0.1，梯度裁剪为 1。Liger + Master 保留 BF16 工作权重、FP32 主权重和 FP32 一、二阶矩。采用梯度检查点，每个微批最多 4 条、4,096 个含填充 token。CUDA 显存不足时改为微批 1 并额外转移部分状态，始终全量训练。

为同时容纳 6,740,512,768 和 7,615,616,512 个参数，分别将一部分 AdamW 状态保存在主机锁页内存。每次更新以连续片段传输，使用 PyTorch fused AdamW 更新所有权重。两进程预估合计约 85 GiB 主机锁页内存，GPU 常驻状态预算每张 69 GiB，另有激活和临时张量。每 1,500 步保存可恢复检查点，写盘过程互斥。主机内存和 PCIe 传输开销会影响速度，不沿用 LoRA 的时间预估。

## 评测

使用同一份本地 GCC HumanEval-Decompile，贪心解码，最多生成 1,024 个 token，提示、BOS 和 EOS 与每个模型的训练配置对应。原始评测检查编译及运行返回值。复核要求首次通过的程序在带主函数退出标记的沙箱中再次连续通过三次。预测以 JSONL 保存，保留原始和复核两种状态。相同架构的 LoRA 与全量使用相同初始推理批量。显存不足时推理批量减半。

## 进度和恢复

- `cat runs/scale/stage` 查看阶段，`tail runs/scale/after.log` 查看控制进程日志。
- 各模型目录下 `eval.log`、`predictions.jsonl`、`scores.json` 分别保存评测日志、生成源码和得分。评测中间文件为 `predictions.tmp`。
- `runs/scale/{ds67-full,q7-full}/` 分别保存两组新训练，包含 `train.log`、`full.jsonl`、`resume.pt`、`final/`、`done.json`。旧适配器不覆盖。
- 若主机重启，先恢复未结束的 scale 队列，再从仓库根目录运行控制入口。控制进程复用已完成阶段，失败时停止跨阶段推进，避免不完整结果进入对比。

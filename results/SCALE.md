# 八模型 Liger + Master 单轮训练

2026-12-26 UTC 在两张 RTX PRO 6000 Blackwell 上启动。任务级并行，每个训练进程只看见一个 GPU UUID。调度器先确认 30 秒内没有计算进程，显存使用低于 512 MiB，利用率不超过 2%。两队列通过文件锁避免重复训练。首批为 GPU 0 的 ds13 和 GPU 1 的 q05。

## 单任务预算

表中是启动时的计划，时间包括训练及中间检查点开销，不含排队、失败重试或评测。ds13、q05 按本次开跑的前几十步和旧实验写盘耗时估算，其余按模型规模、各词表 token 数、是否冻结主干、重计算和微批上限推算。显存回退、磁盘竞争和显卡功率会影响耗时。

| ID | 本地模型目录名 | 初始训练方式 | 最大微批 | 微批 token 上限 | 每轮估计 |
| --- | --- | --- | ---: | ---: | ---: |
| ds13 | deepseek-coder-1.3b-instruct | 全量 | 8 | 16,384 | 1.5–2 小时 |
| ds67 | deepseek-coder-6.7b-base | LoRA | 8 | 8,192 | 5–9 小时 |
| q05 | Qwen2.5-Coder-0.5B-Instruct | 全量 | 8 | 16,384 | 0.8–1.2 小时 |
| q15 | Qwen2.5-Coder-1.5B-Instruct | 全量 | 8 | 16,384 | 1.5–2.5 小时 |
| q3 | Qwen2.5-Coder-3B-Instruct | 全量 | 4 | 8,192 | 3–5 小时 |
| q7 | Qwen2.5-Coder-7B-Instruct | LoRA | 8 | 8,192 | 5–9 小时 |
| q14 | Qwen2.5-Coder-14B | LoRA | 4 | 4,096 | 11–19 小时 |
| q32 | Qwen2.5-Coder-32B | LoRA + 梯度检查点 | 4 | 4,096 | 30–50 小时 |

GPU 0 在 ds13 后优先 q32，GPU 1 在 q05 后优先 q15、q3、ds67、q7、q14。若一侧提前完成则可接手尚未开始的任务。依此顺序预计约 32–52 小时完成两条队列，未计意外重试。并非八个模型都已实际跑出吞吐量。

## 数据和优化器

- 模型根目录为 /home/jiang/share/model。采用原 base 的 213,642 个函数、种子 42、一个 epoch、6,677 步、有效批量 32。按词表内长度分组并打乱，跨词表顺序可能不同。微批仅影响每步累积的次数，保留原分组中的 10 条不足批。4,096 token 上限，保留完整样本。沿用汇编到 C 的文本提示，不额外加入聊天模板。
- DeepSeek 使用既有 142,474,583 个 token，其中 29,292,937 个是监督目标。Qwen 使用 32 位缓存，118,614,175 个 token，其中 23,944,910 个是监督目标。Qwen 在首位使用配置中的 BOS 151643，Instruct EOS 151645，Base EOS 151643。DeepSeek BOS 32013，Instruct EOS 32021，Base EOS 32014。Qwen 重分词后无超长损失。
- Liger 0.8.7 替换 RMSNorm、RoPE、SwiGLU。按因果预测位置只对源码和 EOS 对应的隐状态做词表投影，避免对汇编和填充产生大词表 logits。损失为本次更新内所有目标 token 的平均交叉熵。右侧填充，使用 SDPA。该改动和旧框架损失定义一致，数值舍入与速度可能不同。
- 可训练参数采用 BF16 工作副本和 FP32 主权重。fused AdamW，峰值学习率 2e-5，betas (0.9, 0.95)，权重衰减 0.1，梯度裁剪 1.0，预热 200 步后余弦衰减至 2e-6。为保持可比性，LoRA 也使用这一学习率，未单独调参。
- 全量训练的 BF16 工作权重和梯度、FP32 主权重及 AdamW 两个矩至少占 16 字节/参数，尚未计入激活和更新时临时梯度。6.7B 及以上单卡超过 95.6 GiB，因此直接从 LoRA 开始。冻结 BF16 主干，训练 q/k/v/o、gate/up/down 七类投影，rank 32、alpha 64、dropout 0、无偏置。ds67、q7、q14、q32 分别约 80M、81M、138M、268M 可训练参数。
- 检测到 CUDA OOM 时逐级缩小微批和 token 预算，降至 1 后启用非重入梯度检查点，仍不足则从全量降为 LoRA，再到 NF4 双量化、BF16 计算的 QLoRA。q32 初始就开梯度检查点。同模式从最新保存点恢复，切换训练方式从原始权重重新开始，不混用旧优化器。非 OOM 失败在对应目录写 failed，调度器继续其他任务。

## 监控与文件

项目根目录执行 `python3 -m experiments.scaling.scale_status` 查看实时进度。首批预热、检查点写盘期间 ETA 波动较大。日志在 runs/scale/gpu0.log、gpu1.log 和各 ID 子目录的 train.log。实际配置为 config-run.json，逐步日志为 full.jsonl、lora.jsonl 或 qlora.jsonl。每 1,500 步原子替换恢复文件。done.json 表示训练及最终导出已完成。全量任务保存 Hugging Face 权重到 final/，LoRA 和 QLoRA 保存适配器与分词器，推理时需对应本地原模型。该队列只执行训练，不自动进行 HumanEval。

原始运行使用 Python 3.12、.venv-extra、PyTorch 2.16.0+cu132，完整依赖见 requirements-scale.txt。首次准备 Qwen 缓存使用 `.venv-extra/bin/python -m experiments.scaling.scale_data`，不可在队列运行期间重建。当时的持久会话名为 scale-0 和 scale-1。若工作机重启，在仓库根目录分别执行 `.venv-extra/bin/python -m experiments.scaling.scale_queue 0` 和 `.venv-extra/bin/python -m experiments.scaling.scale_queue 1` 可继续，已完成模型自动跳过。切勿删除运行中的锁文件。

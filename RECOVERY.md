# 模型保留、重训与恢复

**2026-12-31**　22 组实验的本地微调权重及断点均已清理。原始基座和训练缓存保留，以下重训入口默认输出到新目录。历史日志不能恢复模型参数。

2026-12-29 盘点了 18 份已完成的导出。仅统计保存权重的完整单轮实验，排除短测、CPU 验证和未执行的消融。训练代码与配置对应 Git 提交 `d4eac3b`，LLM4Decompile 版本为 `85b364bf093eb2ee4f3687cfe38a203fca89f23e`。

## 清理前先确认恢复目标

| 目标 | 必须保留 |
| --- | --- |
| 加载、推理或评测原全量模型 | 下表标出的整个导出目录，包括所有 SafeTensors 分片、索引、配置和分词器。框架实验可单独排除 resume.pt |
| 加载 LoRA 模型 | 整个 final 目录和 adapter_config.json 中指定的原始基座。使用 PEFT 加载适配器 |
| 从头复现实验 | /home/jiang/share/model 下对应原模型，训练缓存、代码、上游 loader、三个 Python 环境或锁定依赖 |
| 从已保存步骤继续原训练 | 除上述输入外，还要保留该次训练的优化器检查点、配套步骤日志、配置和原目录结构 |

仅删除断点时仍可加载完整导出。本次连同最终导出一起清理，需从头训练。重新训练受硬件、库版本和浮点计算影响，不能保证得到逐字节相同的权重或完全一样的分数。Git 中的哈希清单只能校验文件，不能代替模型备份。需要精确保留原成果时，请将导出和 LoRA 基座另存至独立存储。

## 清理前后校验

在项目根目录运行。以下前两项模型检查仅适用于仍有原导出的工作区。检查脚本读取模型结构、分片索引、基座和训练记录，不需要读取优化器检查点或占用 GPU。

```bash
cd /home/jiang/projects/codex/1225/decompile
CUDA_VISIBLE_DEVICES="" .venv-extra/bin/python verify_exports.py
sha256sum -c results/exports-20261229.sha256
sha256sum -c results/training-inputs.sha256
df -h .
```

导出清单覆盖盘点时已完成的 18 份模型，含权重及相关配置共 108 个文件。训练清单包含本机缓存元数据，重建时文件时间戳可能改变。原始数据制备、上游检出与环境重建参见 [README](README.md)。勿删除 `runs/upstream`、训练缓存、`*.json`、`*.jsonl` 和日志，也不要对整个项目递归删除所有 `.pt`、`.bin` 或 `.tmp` 文件。

## 逐模型重训命令

下表命令从原始基座重训，仅训练和导出，不自动评测。一次选一行，GPU 编号可改为 0 或 1。启动前确认没有其他队列争用同一张卡，启动器会等待连续空闲 30 秒。本机暂存检查点时新旧两份可能同时存在，6.7B 和 7B 全量重训建议预留至少 200 GiB 空间。此表不触发训练。

```bash
cd /home/jiang/projects/codex/1225/decompile
# 只打印命令
python3 retrain.py q15 --gpu 1 --dry-run
# 可选，使用新的目录名
python3 retrain.py q15 --gpu 1 --tag repeat2
```

[重训入口](retrain.py) 默认写入 `runs/retrain/repeat1/<ID>/`，Intel 写入 `runs/retrain/repeat1/intel/q15/`。重训目录与原结果隔离。使用相同 tag 重新启动会读取该重训目录内的检查点，若没有检查点则从头开始。已导出时拒绝覆盖，需换 tag。原始队列会跳过完成标记，因此恢复实验时使用下列入口。

### DeepSeek-Coder-1.3B-Base 六组全量

原目录为 `runs/full/<ID>/`。使用原来的解释器、上游 collator、微批 8 和 16,384 token 上限。计时参数 --warmup 0 与学习率预热分开。

| ID | 框架 | 环境 | 命令 |
| --- | --- | --- | --- |
| colossal | ColossalAI ZeRO-2 | .venv | `python3 retrain.py colossal --gpu 0` |
| master | PyTorch Master | .venv-torch | `python3 retrain.py master --gpu 0` |
| torch | PyTorch AMP | .venv-torch | `python3 retrain.py torch --gpu 0` |
| liger | Liger + Master | .venv-extra | `python3 retrain.py liger --gpu 1` |
| accelerate | Accelerate | .venv-extra | `python3 retrain.py accelerate --gpu 1` |
| deepspeed | DeepSpeed Stage 0 | .venv-extra | `python3 retrain.py deepspeed --gpu 0` |

### 多模型与 Intel 对照

以下均使用 .venv-extra，原始导出在 `runs/scale/<ID>/final/`，Intel 在 `runs/intel/q15/final/`。使用 [固定配置](experiments/scaling/scale_config.py) 的第 0 档，重训不会自动切换 LoRA 或 QLoRA。

| ID | 原模型目录名 | 方式 | 微批 / token 上限 | 命令 |
| --- | --- | --- | --- | --- |
| ds13 | deepseek-coder-1.3b-instruct | 全量 | 8 / 16384 | `python3 retrain.py ds13 --gpu 0` |
| q05 | Qwen2.5-Coder-0.5B-Instruct | 全量 | 8 / 16384 | `python3 retrain.py q05 --gpu 1` |
| q15 | Qwen2.5-Coder-1.5B-Instruct | 全量 AT&T | 8 / 16384 | `python3 retrain.py q15 --gpu 1` |
| q15-intel | Qwen2.5-Coder-1.5B-Instruct | 全量 Intel | 8 / 16384 | `python3 retrain.py q15-intel --gpu 0` |
| q3 | Qwen2.5-Coder-3B-Instruct | 全量 | 4 / 8192 | `python3 retrain.py q3 --gpu 1` |
| ds67 | deepseek-coder-6.7b-base | LoRA | 8 / 8192 | `python3 retrain.py ds67 --gpu 1` |
| q7 | Qwen2.5-Coder-7B-Instruct | LoRA | 8 / 8192 | `python3 retrain.py q7 --gpu 1` |
| q14 | Qwen2.5-Coder-14B | LoRA | 4 / 4096 | `python3 retrain.py q14 --gpu 1` |
| q32 | Qwen2.5-Coder-32B | LoRA | 4 / 4096 | `python3 retrain.py q32 --gpu 0` |
| ds67-full | deepseek-coder-6.7b-base | 全量 | 4 / 4096 | `python3 retrain.py ds67-full --gpu 1` |
| q7-full | Qwen2.5-Coder-7B-Instruct | 全量 | 4 / 4096 | `python3 retrain.py q7-full --gpu 0` |
| ds67i-full | deepseek-coder-6.7b-instruct | 全量 | 4 / 4096 | `python3 retrain.py ds67i-full --gpu 1` |

共用 213,642 条样本、1 epoch、6,677 步、seed 42、有效批量 32、最大长度 4,096、峰值学习率 2e-5、200 步预热后余弦衰减至 2e-6。LoRA 的 rank 为 32，alpha 为 64，dropout 为 0。q32 及三组大模型全量开启梯度检查点。Intel 训练同时需要两种语法的缓存，以便对齐每一步的源码标签。

### IQuest、Seed 和同步归一化

使用 `.venv-extra`，全量训练一轮，微批上限 4，单微批填充后最多 4,096 token。IQuest 为 213,577 条、6,675 步，其余为 213,642 条、6,677 步。G 组沿用 [固定版本下载器和分词命令](README.md#g--iquest-与-seed-全量微调)，H 组使用 [配对数据构造命令](experiments/source_norm/README.md)。已有本地输入时，直接使用下表命令。新工作区运行 H 组需安装 libclang==18.1.1。

| ID | 基座 | 独立重训 |
| --- | --- | --- |
| iq-full | IQuest-Coder-V1-7B-Instruct | `python3 retrain.py iq-full --gpu 0` |
| seed-full | Seed-Coder-8B-Instruct | `python3 retrain.py seed-full --gpu 1` |
| seed-base-full | Seed-Coder-8B-Base | `python3 retrain.py seed-base-full --gpu 1` |
| ds67i-norm | DeepSeek-Coder-6.7B-Instruct | `python3 retrain.py ds67i-norm --gpu 0` |

G 组输出到 `runs/retrain/<tag>/<ID>/final/`，H 组输出到 `runs/retrain/<tag>/source_norm/ds67i-full/final/`。[新增四组历史权重摘要](results/exports-20261231.sha256) 只供核验。

## 原任务的断点续训

六框架和大模型全量使用 resume.pt，B 组和 Intel 使用 full.pt 或 lora.pt。每 1,500 步写盘，6,000 步的快照不等同于 6,677 步的最终导出。大模型全量续训还会读取 full.jsonl。若要保留从中间步骤继续的能力，请备份完整任务目录。

以下以已完成的 ds67i-full 为例。仅在原训练已中断且进程已退出时，使用以下原目录命令恢复。不要在原进程运行时重复启动。

```bash
.venv-extra/bin/python -m experiments.full_tuning.after_scale train --gpu 1 ds67i-full
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 ds67i-full
```

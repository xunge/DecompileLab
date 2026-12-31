# DecompileLab · ExeBench 汇编到 C 的微调实验

[所有模型的重训命令、权重校验与断点恢复](RECOVERY.md)

本项目用 ExeBench 构建汇编与 C 函数对，比较训练框架、模型规模和微调方式，在 GCC HumanEval-Decompile 上评测。每个训练任务只使用一张卡。

**2026-12-31 更新**　已完成 22 组单轮训练和评测。Seed-Coder-8B-Instruct 在两套 AT&T 输入上领先，官方首次通过 354/656，本机首次通过 355/656，严格复核分别为 **353/656（53.81%）** 和 **354/656（53.96%）**。Seed Base 严格复核分别少 9 条和 1 条。

本机已清理全部微调权重、LoRA 适配器和训练断点，保留训练输入、配置、日志与评测记录。请使用 [22 组独立重训命令](RECOVERY.md) 从原始基座重新训练。旧目录中的完成标记可能让原调度器跳过训练。

- **同步归一化**　DeepSeek 6.7B Instruct 的源码与汇编同步改名后，官方和本机严格复核分别提高 1.07 和 1.83 个百分点。两组配对区间均包含零，尚不能确定提升能否稳定复现。
- **Base 与 Instruct**　同为 6.7B 全量微调，Instruct 在官方输入多通过 20 条（+3.05 个百分点），在本机输入多通过 7 条（+1.07 个百分点）。本轮 Instruct 训练耗时 12 小时 33 分 25 秒，平均 3,152 token/s，峰值分配显存 71.00 GiB。
- **全量与 LoRA**　官方输入上，DeepSeek 6.7B Base 全量比 LoRA 多通过 108 条（+16.46 个百分点），Qwen 7B Instruct 多通过 76 条（+11.59 个百分点）。
- **Intel 与 AT&T**　Qwen 1.5B 在本机匹配语法的评测中，Intel 多通过 5 条。配对置信区间覆盖零，暂不能判断哪种语法更好。

[22 组训练与评测统计](results/all-models.csv) · [本机逐题结果](results/local-gcc-cases.csv) · [权重校验清单](results/exports-20261229.sha256)

[评测汇总](#评测汇总) · [环境与数据](#环境与数据) · [执行命令](#执行命令) · [进度与恢复](#进度与恢复)

## 目录

| 实验 | 代码和测试 | 本地输出 |
| --- | --- | --- |
| A · 1.3B Base 短测与六框架单轮对比 | [experiments/frameworks](experiments/frameworks) | `runs/<引擎><种子>/`、`runs/full/<引擎>/` |
| B · 八模型 Liger + Master | [experiments/scaling](experiments/scaling) | `runs/scale/<ID>/` |
| C · 6.7B 与 7B 全量对照、跨模型汇总 | [experiments/full_tuning](experiments/full_tuning) | `runs/scale/{ds67-full,q7-full,ds67i-full}/` |
| D · 函数改名与损失加权消融 | [experiments/ablation](experiments/ablation) | `runs/{base,alias,evidence,both}/` |
| E · 本机 GCC 复评 | [experiments/local_gcc](experiments/local_gcc) | `runs/local_gcc/<ID>/` |
| F · Intel 语法对照 | [experiments/intel](experiments/intel) | `runs/intel/q15/` |
| G · IQuest 与 Seed 全量微调 | [experiments/addons](experiments/addons) | `runs/addons/{iq,seed}-full/` |
| H · DeepSeek 6.7B Instruct 源码与汇编同步归一化 | [experiments/source_norm](experiments/source_norm) | `runs/source_norm/ds67i-full/` |

根目录的 [prepare.py](prepare.py)、[parquet_local.py](parquet_local.py)、[cache.py](cache.py)、[evaluate.py](evaluate.py) 和 [single_gpu.py](single_gpu.py) 负责共享数据、缓存、评测沙箱和单卡调度。训练代码复用 D 的提示与编码、A 的分批逻辑及 B 的模型加载与损失。根目录另保留 `large_train.py` 和 `scale_eval.py` 两个兼容入口，供迁移前启动的调度进程使用。权重、缓存与日志在 Git 忽略的 `runs/`，小型统计和逐题状态在 [results](results)。

## 评测汇总

每个优化级别各 164 题，O0–O3 列为首次通过数。贪心解码最多生成 1,024 个 token，在沙箱内用 GCC 编译并执行测试。**Pass@1** 为首次通过数除以 656。**复核** 要求首次通过的程序另行连续通过三次带 main 返回标记的测试，排除提前退出等情况。未完成的指标统一写作 **—**，不计入排名。参考实现自检和 CPU 单步检查均不计为模型成绩。

### A · DeepSeek-Coder-1.3B-Base

| 引擎 ID | 方案 | O0 | O1 | O2 | O3 | 首次 | Pass@1 | 复核 | 分钟 | token/s | 峰值 GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| liger | Liger + Master | 82 | 44 | 43 | 43 | 212 | 32.32% | 209 | 103.68 | 22,904 | 46.41 |
| torch | PyTorch AMP | 86 | 41 | 43 | 41 | 211 | 32.16% | 207 | 117.97 | 20,128 | 66.63 |
| master | PyTorch Master | 85 | 43 | 48 | 34 | 210 | 32.01% | 207 | 104.90 | 22,636 | 56.63 |
| accelerate | Accelerate | 85 | 41 | 40 | 43 | 209 | 31.86% | 204 | 120.87 | 19,645 | 68.63 |
| colossal | ColossalAI ZeRO-2 | 84 | 35 | 43 | 41 | 203 | 30.95% | 199 | 118.19 | 20,092 | 64.24 |
| deepspeed | DeepSpeed Stage 0 | 82 | 36 | 39 | 44 | 201 | 30.64% | 197 | 116.51 | 20,380 | 56.68 |

后续默认使用 Liger Kernel + BF16 工作权重 + FP32 主权重。它在本轮吞吐量最高、峰值显存最低，与其他框架的分差置信区间均覆盖零。详见[配对统计与配置](results/FULL.md)和[逐题记录](results/base-full-cases.csv)。

早期短测仅比较速度。每个种子跑 72 步，前 8 步不计时，后 64 步计时。两轮合并吞吐按总 token 数除以总时间计算。

| 引擎 | 种子 42 token/s | 种子 43 token/s | 合并 token/s | 峰值 GiB | 验证交叉熵均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| torch | 21,635 | 21,403 | 21,519 | 66.60 | 0.564390 |
| colossal | 23,078 | 23,217 | 23,147 | 64.19 | 0.564292 |
| master | 24,373 | 24,399 | 24,386 | 56.65 | 0.564308 |

[短测统计](results/base-gpu0.json) · [逐步损失](results/base-steps.csv)

### B、C · 八模型与三组全量对照

为便于比较 1.3B 的 Base 和 Instruct 版本，表中加入了实验 A 的 [Liger + Master 全量微调结果](results/base-full.json)（ID 为 `liger`）。

| ID | 模型 | 方式 | O0 | O1 | O2 | O3 | 首次 | Pass@1 | 复核 | 复核率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ds67i-full | DeepSeek-Coder-6.7B-Instruct | 全量 | 109 | 74 | 77 | 71 | 331 | 50.46% | 331 | 50.46% |
| q32 | Qwen2.5-Coder-32B | LoRA | 111 | 68 | 65 | 68 | 312 | 47.56% | 311 | 47.41% |
| ds67-full | DeepSeek-Coder-6.7B-Base | 全量 | 108 | 64 | 71 | 68 | 311 | 47.41% | 310 | 47.26% |
| q7-full | Qwen2.5-Coder-7B-Instruct | 全量 | 113 | 60 | 68 | 64 | 305 | 46.49% | 305 | 46.49% |
| q14 | Qwen2.5-Coder-14B | LoRA | 108 | 64 | 59 | 63 | 294 | 44.82% | 294 | 44.82% |
| q3 | Qwen2.5-Coder-3B-Instruct | 全量 | 98 | 49 | 49 | 53 | 249 | 37.96% | 246 | 37.50% |
| q15 | Qwen2.5-Coder-1.5B-Instruct | 全量 | 99 | 45 | 43 | 43 | 230 | 35.06% | 230 | 35.06% |
| q7 | Qwen2.5-Coder-7B-Instruct | LoRA | 86 | 48 | 50 | 45 | 229 | 34.91% | 228 | 34.76% |
| ds13 | DeepSeek-Coder-1.3B-Instruct | 全量 | 83 | 41 | 52 | 51 | 227 | 34.60% | 224 | 34.15% |
| liger | DeepSeek-Coder-1.3B-Base | 全量 | 82 | 44 | 43 | 43 | 212 | 32.32% | 209 | 31.86% |
| ds67 | DeepSeek-Coder-6.7B-Base | LoRA | 78 | 39 | 45 | 41 | 203 | 30.95% | 203 | 30.95% |
| q05 | Qwen2.5-Coder-0.5B-Instruct | 全量 | 55 | 28 | 21 | 23 | 127 | 19.36% | 126 | 19.21% |

[B、C 已评模型 CSV](results/scale-current.csv) · [656 条逐题状态](results/scale-current-cases.csv) · [八模型配置](results/SCALE.md) · [全量训练与评测细节](results/AFTER_SCALE.md)。旧版 `scale-seven*.csv` 保留为首批七模型快照。

### 全部实验的训练耗时和两套输入对比

按本机首次通过率排序。两套输入共用 164 道题及其测试，差别在于使用官方预生成汇编或本机重新编译的汇编。21 组 AT&T 模型均跑了两套输入。Intel 只评测本机 Intel 汇编。差值按未四舍五入的通过数计算，单位为百分点。训练耗时含中间检查点写盘，不含排队、加载、导出、评测和中断重跑的开销。

| ID | 训练时长（时:分:秒） | 官方 Pass@1 | 官方复核 | 本机 Pass@1 | 本机复核 | 本机减官方 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seed-full | 11:30:06 | 53.96% | 53.81% | 54.12% | 53.96% | +0.15 |
| seed-base-full | 11:53:42 | 52.44% | 52.44% | 53.81% | 53.81% | +1.37 |
| ds67i-norm | 10:33:22 | 51.52% | 51.52% | 52.44% | 52.44% | +0.91 |
| ds67i-full | 12:33:25 | 50.46% | 50.46% | 50.61% | 50.61% | +0.15 |
| ds67-full | 11:05:36 | 47.41% | 47.26% | 49.54% | 49.39% | +2.13 |
| q7-full | 10:46:46 | 46.49% | 46.49% | 48.93% | 48.93% | +2.44 |
| q32 | 24:57:41 | 47.56% | 47.41% | 48.63% | 48.48% | +1.07 |
| q14 | 07:26:00 | 44.82% | 44.82% | 44.97% | 44.97% | +0.15 |
| q3 | 03:07:41 | 37.96% | 37.50% | 40.85% | 40.70% | +2.90 |
| iq-full | 10:35:13 | 39.18% | 39.02% | 40.09% | 40.09% | +0.91 |
| q15-intel | 02:34:35 | — | — | 35.37% | 35.37% | — |
| q15 | 01:25:03 | 35.06% | 35.06% | 34.60% | 34.60% | -0.46 |
| ds13 | 01:29:21 | 34.60% | 34.15% | 33.99% | 33.54% | -0.61 |
| torch | 01:57:58 | 32.16% | 31.55% | 33.99% | 33.54% | +1.83 |
| liger | 01:43:41 | 32.32% | 31.86% | 33.84% | 33.08% | +1.52 |
| accelerate | 02:00:52 | 31.86% | 31.10% | 33.84% | 33.38% | +1.98 |
| colossal | 01:58:11 | 30.95% | 30.34% | 33.38% | 32.77% | +2.44 |
| q7 | 03:48:10 | 34.91% | 34.76% | 32.62% | 32.47% | -2.29 |
| deepspeed | 01:56:31 | 30.64% | 30.03% | 32.62% | 32.16% | +1.98 |
| master | 01:44:54 | 32.01% | 31.55% | 31.86% | 31.25% | -0.15 |
| ds67 | 04:20:21 | 30.95% | 30.95% | 30.49% | 30.49% | -0.46 |
| q05 | 00:36:31 | 19.36% | 19.21% | 20.43% | 20.43% | +1.07 |

### D · 1.3B Base 消融

| 变体 | 函数名 | 目标损失 | 验证进度 | Pass@1 | 复核 |
| --- | --- | --- | --- | ---: | ---: |
| base | 原名 | 标准交叉熵 | CPU 单步 | — | — |
| alias | 同步改名 | 标准交叉熵 | 缓存与编码检查 | — | — |
| evidence | 原名 | 加权 | 缓存与编码检查 | — | — |
| both | 同步改名 | 加权 | CPU 单步 | — | — |

D 使用独立的 ColossalAI 训练循环，微批 2、累积 16。A 的框架分数不能填入 D 的对照行。alias 仅在无冲突且符合条件时将汇编与源码中的函数名统一为 func0。evidence 将类型、运算符、控制流及数字等 token 权重设为 1.6，并按可见指令和目标长度降低信息不足样本的权重。

## 环境与数据

以下 Bash 命令均在仓库根目录运行。当前工作区已具备环境和数据。**已有产物时直接查看进度或汇总，训练期间不要重建缓存或重复启动队列。**

```bash
cd /home/jiang/projects/codex/1225/decompile
python3 -m experiments.scaling.scale_status
cat results/scale-current.csv
```

### 新工作区安装

使用 Linux x86-64、Python 3.12、支持 BF16 的 NVIDIA GPU、GCC、objdump、bubblewrap、libseccomp 和 prlimit。需要本机的模型、训练数据及评测文件，路径见 [prepare.py](prepare.py) 与 [模型配置](experiments/scaling/scale_config.py)。

```bash
mkdir -p runs
python3.12 -m venv .venv
python3.12 -m venv .venv-torch
python3.12 -m venv .venv-extra
.venv/bin/python -m pip install uv
.venv/bin/uv pip install --python .venv/bin/python -r requirements-gpu.txt
.venv/bin/uv pip install --python .venv-torch/bin/python -r requirements-native.txt
.venv/bin/uv pip install --python .venv-extra/bin/python -r requirements-scale.txt
git clone --filter=blob:none --sparse https://github.com/albertan017/LLM4Decompile runs/upstream
git -C runs/upstream sparse-checkout set train/colossalai_llm4decompile
git -C runs/upstream checkout 85b364bf093eb2ee4f3687cfe38a203fca89f23e
```

`.venv` 用于 ColossalAI、历史短测和 A 的统一评测，`.venv-torch` 用于 A 的 PyTorch 单轮实验，`.venv-extra` 用于 Liger、Accelerate、DeepSpeed 和 B、C。只复现 A 时可将最后一个依赖文件换为 `requirements-extra.txt`，它是扩展到八模型之前的版本。

### 数据制备和自检

- 训练集为 `/home/jiang/share/dataset/train_real_compilable/`，模型根目录为 `/home/jiang/share/model/`。
- 评测文件为 `/home/jiang/share/project/jiang/DecIR/decompile-eval/decompile-eval-executable-gcc-obj.json`。
- 原始 885,074 条经近似去重、过滤后剩 414,390 条候选，独立编译成功 216,985 条。按两种命名共同的 4,096 token 上限保留 213,642 条。去重会排除与评测参考实现同哈希的函数，仍可能存在语义近似样本。
- 每条函数按哈希选择 GCC O0–O3 之一。省略行首地址、机器码字节和多余空白，保留指令、跳转目标、立即数、注释与重定位。仅监督源码与 EOS。DeepSeek 原名缓存共 142,474,583 token，Qwen 重分词后共 118,614,175 token。

```bash
.venv/bin/python prepare.py
.venv/bin/python cache.py
.venv-extra/bin/python -m experiments.scaling.scale_data
sha256sum -c SHA256SUMS
.venv/bin/python evaluate.py --self-test
CUDA_VISIBLE_DEVICES="" .venv-extra/bin/python -m unittest -v
```

## 执行命令

单轮实验默认种子 42、有效批量 32、通常 6,677 次更新，分组打乱后部分批次不足 32 条。A–C 使用 AdamW，峰值学习率 2e-5，预热 200 步，余弦衰减至 2e-6，梯度裁剪 1.0。调度入口等待指定显卡连续空闲 30 秒。下列命令按实验选用，已有结果的目录如需独立重跑，请另建工作区。

### A · 短测与六框架

```bash
# 短测，按原始顺序在 GPU 0 上串行执行
for job in torch42 colossal42 colossal43 torch43 master42 master43; do
    BASE_GPU=0 .venv/bin/python single_gpu.py "${job%??}" --seed "${job: -2}" --out "runs/$job" || break
done
python3 -m experiments.frameworks.compare_base

# 两组可分别在两个终端执行，每个引擎训练完成后自动评测
python3 -m experiments.frameworks.full_compare --gpu 0 --jobs colossal master torch deepspeed
python3 -m experiments.frameworks.full_compare --gpu 1 --jobs liger accelerate

# 六组完成后汇总。audit 和 report_full 会更新复核记录与统计文件
python3 -m experiments.frameworks.full_compare --summary-only --jobs colossal master torch deepspeed liger accelerate
python3 -m experiments.frameworks.audit
python3 -m experiments.frameworks.report_full
sha256sum -c results/base-full.sha256
```

只跑某个框架时仅在 `--jobs` 后保留该引擎 ID。调度器自动选择解释器，复用已有的 `metrics.json` 和 `scores.json`。单独重新生成预测会覆盖原预测，下面以 Liger 为例，先确认 GPU 空闲，之后重新执行复核和汇总。

```bash
CUDA_VISIBLE_DEVICES="$(python3 -c 'from single_gpu import wait_idle; print(wait_idle("1"))')" .venv/bin/python evaluate.py --model runs/full/liger
python3 -m experiments.frameworks.audit liger
python3 -m experiments.frameworks.report_full
```

### B · 八模型

两个队列通过文件锁分配模型，可分别在两个终端运行。单卡复现只需启动其中一个队列，它也会遍历全部八个模型。训练结束后执行评测。

```bash
.venv-extra/bin/python -u -m experiments.scaling.scale_queue 0
.venv-extra/bin/python -u -m experiments.scaling.scale_queue 1
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 ds13 q05 q15 q3 ds67 q7 q14 q32
python3 -m experiments.full_tuning.export_scale
```

单模型示例使用 q7，替换为表中的 B 组任意 ID 即可。以下独立入口与队列二选一。初始配置和显存不足时的回退顺序见 [scale_config.py](experiments/scaling/scale_config.py)。LoRA 使用 rank 32、alpha 64、dropout 0，覆盖注意力与 MLP 的七类投影。本轮没有使用 QLoRA。

```bash
.venv-extra/bin/python -m experiments.scaling.scale_queue 0 --only q7
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 q7
```

### C · 全量对照

三组均从各自原始权重开始，梯度检查点开启，微批上限 4，微批 token 上限 4,096，部分 AdamW 状态放在主机内存。两组并发期间曾有进程被杀，当前机器建议按以下顺序串行执行。任一模型导出后即可单独评测。

```bash
.venv-extra/bin/python -m experiments.full_tuning.after_scale train --gpu 1 ds67-full
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 ds67-full
.venv-extra/bin/python -m experiments.full_tuning.after_scale train --gpu 0 q7-full
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 0 q7-full

# 6.7B Instruct 使用与 Base 相同的汇编提示和分批策略，采用自身 EOS 32021
.venv-extra/bin/python -m experiments.full_tuning.after_scale train --gpu 1 ds67i-full
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 ds67i-full

# export_scale 包含已完成的 Instruct 结果。report 仅对原十组生成全量与 LoRA 配对比较
python3 -m experiments.full_tuning.export_scale
python3 -m experiments.full_tuning.after_scale report
```

`export_scale` 校验每组 656 个题目与优化级别组合及分项统计，更新 `results/scale-current*.csv`。README 为人工记录的日期快照。完整配对结果写入 `runs/scale/comparison.json`。历史并行调度命令为 `.venv-extra/bin/python -u -m experiments.full_tuning.after_scale`，仅用于 B 的前七个模型已导出且 q32 已排入队列时，勿与上述分步命令同时运行。

### D · 消融与 CPU 检查

```bash
.venv/bin/python prepare.py --limit 4096 --out runs/pilot.jsonl
.venv/bin/python -m experiments.ablation.train --cpu-smoke --pairs runs/pilot.jsonl --variant base
.venv/bin/python -m experiments.ablation.train --cpu-smoke --pairs runs/pilot.jsonl --variant both

# 执行四组单卡训练和评测，自动调度两张卡
export COLOSSAL_FRAME="$PWD/runs/upstream/train/colossalai_llm4decompile"
.venv/bin/python -m experiments.ablation.schedule
```

只运行单个变体时，可用以下命令代替四组调度。替换 `variant` 为 base、alias、evidence 或 both。

```bash
variant=alias
export COLOSSAL_FRAME="$PWD/runs/upstream/train/colossalai_llm4decompile"
gpu=$(python3 -c 'from single_gpu import wait_idle; print(wait_idle("0"))')
CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=1 --module experiments.ablation.train --variant "$variant" &&
CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python evaluate.py --model "runs/$variant"
```

## 进度与恢复

```bash
nvidia-smi
python3 -m experiments.scaling.scale_status
tail -n 3 runs/scale/q7-full/full.jsonl
tail -n 5 runs/scale/recovery.log
cat runs/scale/ds67-full/scores.json
```

- A 的全量权重位于 `runs/full/<引擎>/model.safetensors`。B、C 在 `runs/scale/<ID>/final/` 保存完整权重或适配器。加载适配器时仍需原模型。
- B、C 的 `config-run.json` 记录实际参数，`done.json` 标记导出完成，`predictions.jsonl` 和 `scores.json` 记录逐题预测和分数。以各模型文件为准，旧调度器的 `stage` 只反映部分阶段。
- 训练中断后先确认旧任务已退出，再重新执行对应调度命令。A 的单轮训练及 B、C 每 1,500 步写恢复点。写盘时 GPU 可能空闲，等待临时文件原子替换后才有新检查点。没有检查点时从原模型开始。不要删除运行中的锁或临时文件。

## E · 本机 GCC 重编译评测

[生成与调度脚本](experiments/local_gcc) 使用官方 JSON 中的 `c_func` 和 `c_test` 组成同一编译单元。每题用 GCC 13.3.0 分别以 O0、O1、O2、O3 链接 PIE 可执行文件，附加 `-std=gnu11 -fcf-protection=branch -lm`，再用 GNU objdump 2.42 的 `-d --disassemble=func0` 提取目标函数。保留 AT&T 语法、跳转目标、PLT 符号以及与原版一致的换行字节尾部，去掉行首地址和井号注释。模型只读取目标函数汇编。编译器、链接器、选项和数据哈希见 [本轮清单](results/local-gcc-manifest.json)。

656 条输入归一化后有 175 条与官方一致，另外 481 条有差异。全部重新推理。六个框架检查点沿用 A 的评测环境，八个模型和三份全量对照沿用 B、C 的环境。仅在 GPU 连续空闲 30 秒后派发任务，GPU 1 优先完成已安排的 ds67i-full 官方评测。每份结果独立保存在 `runs/local_gcc/<ID>/`，不覆盖原始预测。

```bash
# 在仓库根目录生成数据。已有相同数据时无需重建
python3 -m experiments.local_gcc.build
# 启动或恢复后台队列。已有会话时只需查看下面的日志和表格
tmux new-session -d -s local-gcc-eval 'python3 -u -m experiments.local_gcc.queue >>runs/local_gcc/queue.log 2>&1; echo $? >runs/local_gcc/queue.exit'
tail -n 10 runs/local_gcc/queue.log
cat runs/local_gcc/comparison.csv
# 所有实验完成后，核对逐题预测并更新公开汇总和本机逐题表
python3 -m experiments.local_gcc.export
```

表中 official_pass、local_pass、local_audited 为 656 条中的通过数，delta_pp 为本机首次通过率减官方首次通过率的百分点差。各优化级别分母均为 164。空白表示暂无成绩。中断后保留目录并重启队列即可跳过完整结果、续评部分预测。

## F · Qwen2.5-Coder-1.5B-Instruct 汇编语法对照

用实验 B 的 q15 全量模型作 AT&T 基线。Intel 从同一份原始 Instruct 权重开始，保留原函数、GCC 参数、优化等级和 Qwen 目标 token，反汇编时增加 `-M intel`。训练前逐条核对目标并沿用 AT&T 的每步样本分组。若填充后超过 16,384 token，仅拆分微批。两组均为 Liger + Master 全量微调 1 epoch，学习率 2e-5，种子 42，最大长度 4,096，有效批量 32，微批最多 8 条。

| ExeBench 函数 test_ptr，O3 | AT&T | Intel |
| --- | --- | --- |
| 函数名 | `<test_ptr>:` | `<test_ptr>:` |
| 入口 | `endbr64` | `endbr64` |
| 读取第二个指针 | `mov (%rsi),%eax` | `mov eax,DWORD PTR [rsi]` |
| 累加第一个指针指向的值 | `add (%rdi),%eax` | `add eax,DWORD PTR [rdi]` |
| 返回 | `ret` | `ret` |

在根目录执行。先完成 A、B 的数据准备及 E 的本机 AT&T 评测集生成。已有数据时无需重建。

```bash
python3 -m experiments.intel.build
RAYON_NUM_THREADS=8 .venv-extra/bin/python -m experiments.intel.tokenize_data
python3 -m experiments.intel.benchmark
# 与 E 共用一个后台会话。恢复时用此命令替代 E 的启动命令
tmux new-session -d -s local-gcc-eval 'python3 -u -m experiments.local_gcc.queue --intel >>runs/local_gcc/queue.log 2>&1; echo $? >runs/local_gcc/queue.exit'
tail -n 5 runs/local_gcc/queue.log
cat runs/intel/qwen.json
tail -n 2 runs/intel/q15/full.jsonl
python3 -m experiments.intel.compare
```

若仅单独执行 Intel 训练和评测，确认没有其他调度器正在使用该卡，再执行以下命令。训练入口会自动恢复最近的检查点，跳过已完成的阶段。

```bash
gpu=$(python3 -c 'from single_gpu import wait_idle; print(wait_idle("0"))') &&
CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTORCH_ALLOC_CONF=expandable_segments:True .venv-extra/bin/python -u -m experiments.intel.train
```

[训练集生成](experiments/intel/build.py) · [标签与缓存对齐](experiments/intel/tokenize_data.py) · [训练和评测](experiments/intel/train.py) · [配对比较](experiments/intel/compare.py)

训练样本保存在 `runs/intel/intel.jsonl`，训练实际读取 `runs/intel/qwen.bin`。两组分别用本机 GCC 构建的对应语法评测 164 题 × 4 个优化等级。比较 `runs/local_gcc/q15/` 与 `runs/intel/q15/` 的逐题输出，结果写入 `runs/intel/comparison.json`。正差值代表 Intel 更高。置信区间按题号成组重采样 10,000 次，不包含随机种子波动。原版汇编的 35.06% 仅作历史参考。

| 输入语法 | O0 | O1 | O2 | O3 | 首次通过 | Pass@1 | 复核率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AT&T | 100 | 45 | 42 | 40 | 227 | 34.60% | 34.60% |
| Intel | 92 | 52 | 46 | 42 | 232 | 35.37% | 35.37% |

Intel 在 O1–O3 合计多通过 13 条，在 O0 少通过 8 条，总差值为 **+0.76 个百分点**，95% 配对置信区间为 **[−2.59, +4.12]** 个百分点。两组都只有一个训练种子。Intel 训练耗时 2:34:35，AT&T 为 1:25:03。两次运行的负载未受控，不能把耗时差归因于语法。[配对统计](results/intel-comparison.json)


## G · IQuest 与 Seed 全量微调

三组从各自官方权重出发，使用实验 C 的 AT&T 提示、模型原生分词器和相同长度限制，不套聊天模板。对 ExeBench 基线样本重新分词，超过 4,096 token 时跳过整条，不截断源码。

| ID | 官方仓库 | GPU | 样本数 | 超长排除 | 总 token | 更新步数 | 官方 Pass@1 | 本机 Pass@1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iq | [IQuestLab/IQuest-Coder-V1-7B-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-7B-Instruct) | 0 | 213,577 | 65 | 136,297,953 | 6,675 | 39.18% | 40.09% |
| seed | [ByteDance-Seed/Seed-Coder-8B-Instruct](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct) | 1 | 213,642 | 0 | 123,480,497 | 6,677 | 53.96% | 54.12% |
| seed-base | [ByteDance-Seed/Seed-Coder-8B-Base](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Base) | 1 | 213,642 | 0 | 123,480,497 | 6,677 | 52.44% | 53.81% |

[下载器](experiments/addons/download.py) 固定模型版本，按仓库清单校验分片。IQuest 本版本使用分离的 Q/K/V、标准 RoPE、RMSNorm 和 SwiGLU，未启用 QKV 裁剪和滑窗。采用原生 Llama 实现，按分片核对全部参数名和形状。IQuest 使用 BOS 1、EOS 75864，Seed 使用 BOS 0、EOS 2，保留各自的注意力 dropout。

每个进程单卡运行。Liger + BF16 工作权重 + FP32 主权重，分段 AdamW，梯度检查点，单轮全量，微批上限 4、含填充 token 上限 4,096，有效批量 32，学习率 2e-5，预热 200 步后余弦衰减至 2e-6，种子 42。GPU 优化器与权重预算 79 GiB，减少双任务同时运行时的主机内存占用。显存不足时微批降至 1，保持全量。每 1,500 步保存 FP32 主权重、AdamW 状态和随机数状态。同目录实验写盘互斥，写完原子替换上一份。原启动命令会从最近完整检查点恢复，已完成的导出会跳过训练。每次训练完成后依次运行官方和本机 GCC HumanEval，各 656 条。

以下命令在已完成 A 的缓存及 E 的本机评测集准备后使用。已有后台会话时仅执行状态查询。

```bash
for key in iq seed seed-base; do
    python3 -m experiments.addons.download "$key" || break
    RAYON_NUM_THREADS=10 .venv-extra/bin/python -m experiments.addons.data "$key" || break
done
CUDA_VISIBLE_DEVICES="" .venv-extra/bin/python -m experiments.addons.check iq seed seed-base
tmux new-session -d -s addons-iq '.venv-extra/bin/python -u -m experiments.addons.run iq 0 >>runs/addons/iq-controller.log 2>&1'
tmux new-session -d -s addons-seed '.venv-extra/bin/python -u -m experiments.addons.run seed 1 >>runs/addons/seed-controller.log 2>&1'
python3 -m experiments.addons.status
```

Seed Base 对照沿用 Seed Instruct 的原名 AT&T 样本和训练参数。两者使用独立目录。等 GPU 1 的 Seed Instruct 训练及两套评测结束，再运行以下命令。先逐字节比较样本，再启动单卡训练和自动评测。

```bash
cmp runs/addons/seed/data.bin runs/addons/seed-base/data.bin && \
tmux new-session -d -s addons-seed-base '.venv-extra/bin/python -u -m experiments.addons.run seed-base 1 >>runs/addons/seed-base-controller.log 2>&1'
```

各任务目录内 `train.log`、`full.jsonl` 记录训练日志和逐步统计，`resume.pt` 为最近一份中间快照，`final/` 为最终导出，`scores.json` 与 `local/scores.json` 分别对应官方和本机评测。


## H · DeepSeek-Coder-6.7B-Instruct 源码与汇编同步归一化

[生成与训练命令](experiments/source_norm/README.md) · [五组前后示例](experiments/source_norm/EXAMPLES.md) · [配对统计](results/source-norm-comparison.json)

两组使用同一批 213,642 条 ExeBench 样本，保持学习率、优化器、有效批量和随机种子一致。208,728 条源码发生改名，其中 202,766 条汇编也发生改名。改变的是两侧的符号命名，单凭本实验不能分离源码改名和输入改名各自的贡献。

| 严格复核 | 原名 | 同步改名 | 新增通过 | 退步 | 差值（百分点） | 95% 配对区间（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 | 331/656 | 338/656 | 57 | 50 | +1.07 | −3.05 至 +5.18 |
| 本机 GCC | 332/656 | 344/656 | 67 | 55 | +1.83 | −2.74 至 +6.55 |

按 164 个函数进行 10,000 次配对自助抽样，每次保留同一函数的四个优化等级。两套输入均有净提升，但区间均跨零。该区间未包含不同训练种子带来的波动。

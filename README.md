# DecompileLab · 从汇编到 C 的微调实验

用 ExeBench 在单张 GPU 上微调代码模型，再用 HumanEval-Decompile 检验生成的 C 函数能否编译并通过测试。共完成 **22 组**单轮训练。

**Seed-Coder-8B-Instruct 在两套评测中都排名第一**，本机 GCC 通过 354/656（53.96%），官方汇编通过 353/656（53.81%）。同参数训练的 Seed Base 在本机只少通过 1 条，在官方少通过 9 条。

## 模型复核结果

按本机 GCC 复核率降序排列。每套评测包含 164 个函数，每个函数分别以 O0、O1、O2、O3 编译，共 656 条。表中各档数字为通过数，每档满分 164。**只统计严格复核通过的结果**，即生成程序通过测试后，还要在检查主函数返回标记的条件下连续通过三次。

| 模型 | 微调方式 | 本机 GCC | 官方汇编 | 本机 O0 / O1 / O2 / O3 | 官方 O0 / O1 / O2 / O3 | 训练时长 | 重训 ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Seed-Coder-8B-Instruct | 全量 | 354（53.96%） | 353（53.81%） | 120 / 84 / 78 / 72 | 118 / 73 / 83 / 79 | 11:30:06 | `seed-full` |
| Seed-Coder-8B-Base | 全量 | 353（53.81%） | 344（52.44%） | 113 / 78 / 80 / 82 | 110 / 74 / 79 / 81 | 11:53:42 | `seed-base-full` |
| DeepSeek-Coder-6.7B-Instruct | 全量 · 同步改名 | 344（52.44%） | 338（51.52%） | 116 / 78 / 76 / 74 | 113 / 67 / 81 / 77 | 10:33:22 | `ds67i-norm` |
| DeepSeek-Coder-6.7B-Instruct | 全量 | 332（50.61%） | 331（50.46%） | 110 / 73 / 73 / 76 | 109 / 74 / 77 / 71 | 12:33:25 | `ds67i-full` |
| DeepSeek-Coder-6.7B-Base | 全量 | 324（49.39%） | 310（47.26%） | 109 / 65 / 75 / 75 | 108 / 63 / 71 / 68 | 11:05:36 | `ds67-full` |
| Qwen2.5-Coder-7B-Instruct | 全量 | 321（48.93%） | 305（46.49%） | 116 / 73 / 68 / 64 | 113 / 60 / 68 / 64 | 10:46:46 | `q7-full` |
| Qwen2.5-Coder-32B | LoRA | 318（48.48%） | 311（47.41%） | 111 / 72 / 70 / 65 | 111 / 68 / 65 / 67 | 24:57:41 | `q32` |
| Qwen2.5-Coder-14B | LoRA | 295（44.97%） | 294（44.82%） | 105 / 63 / 65 / 62 | 108 / 64 / 59 / 63 | 07:26:00 | `q14` |
| Qwen2.5-Coder-3B-Instruct | 全量 | 267（40.70%） | 246（37.50%） | 100 / 54 / 57 / 56 | 98 / 49 / 48 / 51 | 03:07:41 | `q3` |
| IQuest-Coder-V1-7B-Instruct | 全量 | 263（40.09%） | 256（39.02%） | 101 / 58 / 53 / 51 | 103 / 53 / 53 / 47 | 10:35:13 | `iq-full` |
| Qwen2.5-Coder-1.5B-Instruct | 全量 · Intel | 232（35.37%） | — | 92 / 52 / 46 / 42 | — | 02:34:35 | `q15-intel` |
| Qwen2.5-Coder-1.5B-Instruct | 全量 | 227（34.60%） | 230（35.06%） | 100 / 45 / 42 / 40 | 99 / 45 / 43 / 43 | 01:25:03 | `q15` |
| DeepSeek-Coder-1.3B-Instruct | 全量 | 220（33.54%） | 224（34.15%） | 84 / 41 / 49 / 46 | 83 / 40 / 51 / 50 | 01:29:21 | `ds13` |
| DeepSeek-Coder-1.3B-Base | 全量 | 217（33.08%） | 209（31.86%） | 80 / 50 / 43 / 44 | 82 / 43 / 42 / 42 | 01:43:41 | `liger` |
| Qwen2.5-Coder-7B-Instruct | LoRA | 213（32.47%） | 228（34.76%） | 83 / 45 / 39 / 46 | 86 / 48 / 50 / 44 | 03:48:10 | `q7` |
| DeepSeek-Coder-6.7B-Base | LoRA | 200（30.49%） | 203（30.95%） | 76 / 39 / 40 / 45 | 78 / 39 / 45 / 41 | 04:20:21 | `ds67` |
| Qwen2.5-Coder-0.5B-Instruct | 全量 | 134（20.43%） | 126（19.21%） | 58 / 31 / 22 / 23 | 55 / 28 / 21 / 22 | 00:36:31 | `q05` |

除 Intel 组外均使用 AT&T 语法。Intel 组仅评测本机生成的 Intel 汇编，官方列的横线表示未评测。DeepSeek 1.3B Base 在主表中采用 Liger + Master，与文末六框架表共用同一次训练。训练时长按时、分、秒记录，含中间检查点写盘，不含排队、加载、导出和评测。

[逐模型重训命令](RECOVERY.md) · [实验数据](results/all-models.csv) · [本机逐题记录](results/local-gcc-cases.csv) · [框架对照](#框架对照)

## 同条件对比

| 对照 | 本机净增 | 官方净增 | 比较条件 |
| --- | ---: | ---: | --- |
| Seed 8B Instruct 相对 Base | +1 | +9 | 相同训练样本和参数 |
| DeepSeek 6.7B Instruct 相对 Base | +8 | +21 | 均为全量微调，原名 AT&T |
| DeepSeek 6.7B Base 全量相对 LoRA | +124 | +107 | 相同模型和输入语法 |
| Qwen 7B Instruct 全量相对 LoRA | +108 | +77 | 相同模型和输入语法 |
| DeepSeek 6.7B Instruct 同步改名相对原名 | +12 | +7 | 源码和汇编共用符号映射 |
| Qwen 1.5B Instruct Intel 相对 AT&T | +5 | — | 训练与评测使用匹配的语法 |

### 源码与汇编同步改名

对 213,642 条样本中的 208,728 条源码改名，其中 202,766 条汇编也发生变化。自定义函数在源码、跳转目标和重定位中共用同一个名字。保留标准库函数、字符串、数值、数组数据和跳转偏移。两侧一起改名，因此结果不能单独归因于源码改名。

官方评测新增通过 57 条、退步 50 条，净增 **1.07 个百分点**，95% 配对区间为 −3.05 至 +5.18。本机新增通过 67 条、退步 55 条，净增 **1.83 个百分点**，区间为 −2.74 至 +6.55。两组区间均包含零，尚不能确定收益是否稳定。

[五组真实示例](experiments/source_norm/EXAMPLES.md) · [实现与复现命令](experiments/source_norm/README.md) · [配对统计](results/source-norm-comparison.json)

### Intel 与 AT&T

Qwen 1.5B 在 Intel 输入上，O0 少通过 8 条，O1–O3 合计多通过 13 条。净增 **0.76 个百分点**，95% 配对区间为 −2.59 至 +4.12，尚不足以判断哪种语法更好。[语法对照统计](results/intel-comparison.json)

以上区间均按 164 个函数做 10,000 次配对自助抽样，同一函数的四个优化等级共同抽取。实验只使用一个训练种子，区间不包含训练随机性。

## 训练和评测方法

- **训练**　每个任务单卡运行 1 个 epoch，种子 42，目标有效批量 32。默认使用 Liger Kernel、BF16 工作权重与 FP32 主权重。AdamW 峰值学习率 2e-5，预热 200 步后余弦下降到 2e-6，梯度裁剪 1.0。LoRA 使用 rank 32、alpha 64、dropout 0。
- **数据**　ExeBench 原始 885,074 条，去重和过滤后 414,390 条，独立编译成功 216,985 条。按 4,096 token 长度限制筛出 213,642 条。IQuest 重新分词后另有 65 条超长，训练 213,577 条、6,675 步，其余各组 6,677 步。
- **输入**　每个训练函数按哈希选择 GCC O0–O3 中的一档。去除行首地址、机器码和多余空白，保留指令、目标、立即数、注释和重定位。统一使用汇编到源码的提示，不套聊天模板，仅监督源码与 EOS。
- **评测**　贪心解码，最多生成 1,024 个 token，在沙箱中编译和运行测试。本机用 GCC 13.3.0 重新编译参考函数及测试，再用 objdump 2.42 提取目标函数。两套测试相同，656 条 AT&T 输入中有 481 条归一化后仍不同。[本机编译清单](results/local-gcc-manifest.json)

## 复现指南

原工作区已清理微调权重、LoRA 适配器和断点，保留训练输入、配置、日志及评测记录。已有完成标记时，使用 [独立重训入口](RECOVERY.md) 避免跳过训练。用主表的重训 ID 替换下面的 `seed-base-full` 即可。独立重训只训练并导出，完整评测流程见下方新工作区命令。

```bash
python3 retrain.py seed-base-full --gpu 1 --dry-run
python3 retrain.py seed-base-full --gpu 1 --tag repeat1
```

以下命令从仓库根目录执行。每个训练任务只占用一张 GPU，调度器等待显卡连续空闲 30 秒。不要让不同队列同时调度同一张卡。

<details>
<summary>环境安装与基础数据准备</summary>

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

归一化实验还需要 `libclang==18.1.1`。训练集、原始模型和评测文件默认位置如下。

- 训练集为 `/home/jiang/share/dataset/train_real_compilable/`，模型根目录为 `/home/jiang/share/model/`。
- 评测文件为 `/home/jiang/share/project/jiang/DecIR/decompile-eval/decompile-eval-executable-gcc-obj.json`。

```bash
.venv/bin/python prepare.py
.venv/bin/python cache.py
.venv-extra/bin/python -m experiments.scaling.scale_data
sha256sum -c SHA256SUMS
.venv/bin/python evaluate.py --self-test
CUDA_VISIBLE_DEVICES="" .venv-extra/bin/python -m unittest -v
```

</details>

<details>
<summary>八模型训练与全量对照（B、C）</summary>

两个队列通过文件锁分配模型，可分别在两个终端运行。单卡复现只需启动其中一个队列，它也会遍历全部八个模型。训练结束后执行评测。

```bash
.venv-extra/bin/python -u -m experiments.scaling.scale_queue 0
.venv-extra/bin/python -u -m experiments.scaling.scale_queue 1
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 ds13 q05 q15 q3 ds67 q7 q14 q32
python3 -m experiments.full_tuning.export_scale
```

单独训练 Qwen 7B LoRA 时使用以下两条命令，其他模型 ID 见 [训练配置](experiments/scaling/scale_config.py)。

```bash
.venv-extra/bin/python -m experiments.scaling.scale_queue 0 --only q7
.venv-extra/bin/python -m experiments.full_tuning.after_scale eval --gpu 1 q7
```

**三组全量对照**

三组均从各自原始权重开始，梯度检查点开启，微批上限 4，微批 token 上限 4,096，部分 AdamW 状态放在主机内存。为降低主机内存占用，建议按以下顺序串行执行。任一模型导出后即可单独评测。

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

</details>

<details>
<summary>本机 GCC 评测和 Intel 对照（E、F）</summary>

先生成本机评测输入。下面的队列会处理基础模型和框架实验，并附加 Intel 训练与评测。仅执行 AT&T 评测时，跳过 Intel 的三条数据命令并去掉 `--intel`。待队列完成后再汇总。

```bash
python3 -m experiments.local_gcc.build
python3 -m experiments.intel.build
RAYON_NUM_THREADS=8 .venv-extra/bin/python -m experiments.intel.tokenize_data
python3 -m experiments.intel.benchmark
python3 -u -m experiments.local_gcc.queue --intel
python3 -m experiments.intel.compare
python3 -m experiments.local_gcc.export
```

[训练集生成](experiments/intel/build.py) · [标签与缓存对齐](experiments/intel/tokenize_data.py) · [训练和评测](experiments/intel/train.py) · [配对比较](experiments/intel/compare.py)

</details>

### G · IQuest 与 Seed 全量微调

在基础训练缓存和本机评测集准备好后运行。三组任务均使用梯度检查点，微批最多 4 条，填充后最多 4,096 token，部分 AdamW 状态存放在主机内存。Seed 两组训练前核对分词缓存。任务依次完成训练、官方评测和本机评测。

<details>
<summary>下载、校验与单卡运行命令</summary>

```bash
for key in iq seed seed-base; do
    python3 -m experiments.addons.download "$key" || break
    RAYON_NUM_THREADS=10 .venv-extra/bin/python -m experiments.addons.data "$key" || break
done
CUDA_VISIBLE_DEVICES="" .venv-extra/bin/python -m experiments.addons.check iq seed seed-base
cmp runs/addons/seed/data.bin runs/addons/seed-base/data.bin
.venv-extra/bin/python -u -m experiments.addons.run iq 0
.venv-extra/bin/python -u -m experiments.addons.run seed 1
.venv-extra/bin/python -u -m experiments.addons.run seed-base 1
```


</details>

同步改名实验见 [H 组复现指南](experiments/source_norm/README.md)。所有实验完成后，运行 `python3 -m experiments.local_gcc.export` 重新汇总逐题记录。README 使用汇总文件中的 `official_audited_*` 和 `local_audited_*` 字段。

## 框架对照

实验 A 固定 DeepSeek-Coder-1.3B-Base、训练数据和训练轮数，比较六种全量微调方案。按耗时从短到长排序。**Liger + Master** 用时最短、峰值显存最低，官方复核通过 209 条。本机复核通过数最高的是 PyTorch AMP，共 220 条。

| 框架 | 本机 GCC | 官方汇编 | 训练时长 | token/s | 峰值显存 GiB | 重训 ID |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Liger + Master | 217（33.08%） | 209（31.86%） | 01:43:41 | 22,904 | 46.41 | `liger` |
| PyTorch Master | 205（31.25%） | 207（31.55%） | 01:44:54 | 22,636 | 56.63 | `master` |
| DeepSpeed Stage 0 | 211（32.16%） | 197（30.03%） | 01:56:31 | 20,380 | 56.68 | `deepspeed` |
| PyTorch AMP | 220（33.54%） | 207（31.55%） | 01:57:58 | 20,128 | 66.63 | `torch` |
| ColossalAI ZeRO-2 | 215（32.77%） | 199（30.34%） | 01:58:11 | 20,092 | 64.24 | `colossal` |
| Accelerate | 219（33.38%） | 204（31.10%） | 02:00:52 | 19,645 | 68.63 | `accelerate` |

<details>
<summary>实验 A 的速度短测、单轮训练与复核命令</summary>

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
```

</details>

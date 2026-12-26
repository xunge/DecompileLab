# ExeBench 汇编到 C 的单卡实验

[八模型单轮训练设计、预计耗时和进度入口](results/SCALE.md)

本项目已完成六组全量实验。[完整训练与 HumanEval 评测报告](results/FULL.md) 包含各优化级别通过数、复测、显存、耗时和复现入口。单轮训练推荐 Liger + Master。以下短测仅覆盖早期三个方案。

## GPU 0 上的 base 短测结果

推荐 `master`，即常驻 BF16 工作权重、FP32 主权重的原生 PyTorch。两轮合计比 ColossalAI ZeRO-2 快 5.35%，峰值分配显存少 7.55 GiB。常规 AMP 在这项测试中最慢。结论仅适用于下述单卡配置。

| 实现 | 种子 42 token/s | 种子 43 token/s | 合并 token/s | 峰值 GiB | 验证交叉熵均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch AMP | 21,635 | 21,403 | 21,519 | 66.60 | 0.564390 |
| ColossalAI ZeRO-2 | 23,078 | 23,217 | 23,147 | 64.19 | 0.564292 |
| PyTorch master | 24,373 | 24,399 | 24,386 | 56.65 | 0.564308 |

设备为 RTX PRO 6000 Blackwell，逻辑编号 0，物理 UUID 为 GPU-c2c40390-c445-a3fd-5b65-1067cfe4e3bc。六次任务串行，顺序为 torch42、colossal42、colossal43、torch43、master42、master43。每次从原始权重启动，按完整一轮的学习率计划训练前 72 步。前 8 步预热，后 64 步同步计时。每步 32 个样本，每个微批最多 8 个样本、16,384 个含填充 token。合并吞吐用两轮非填充 token 总数 2,796,175 除以总计时，包含数据整理、前向、反向和参数更新。显存为计时区间 PyTorch 峰值分配量。两轮各自保留接下来的 256 条样本计算目标 token 交叉熵，再对两轮取均值。该指标只反映短期训练，无法区分 HumanEval 表现。短测未执行完整一轮或保存权重。

[实测汇总](results/base-gpu0.json) · [逐步损失](results/base-steps.csv)

## 只验证 base 的单卡入口

当前工程在 `.venv` 中使用 Python 3.12、PyTorch 2.8.0+cu128、ColossalAI 0.6.0、Transformers 5.17.0。工作目录为仓库根目录。当前机器已经安装环境、检出上游并做好缓存。复现时先激活环境。

```bash
source .venv/bin/activate
python -m unittest -q
sha256sum -c SHA256SUMS
export BASE_GPU=0
for seed in 42 43; do
    for engine in torch colossal master; do
        python single_gpu.py "$engine" --seed "$seed" --out "runs/$engine$seed" || exit 1
    done
done
python compare_base.py
```

`single_gpu.py` 等待 GPU 连续 30 秒没有计算进程，显存低于 512 MiB 且利用率不超过 2%，然后按 UUID 只暴露这张卡。所有配置均为 base 全参数训练。torch 使用常规 PyTorch AMP，colossal 使用 ColossalAI Booster 的 ZeRO-2 插件，master 使用原生 PyTorch BF16 工作权重和 FP32 主权重。默认只做短测，指定 `--epoch` 时训练完整一轮并将模型保存在 `--out` 下。短测不会保存权重。独立训练循环复用 LLM4Decompile 的 DataCollatorForSupervisedDataset，使用相同的 SDPA、目标 token 损失和 fused AdamW。

新建环境和检出上游的命令如下。GPU 依赖锁定文件适用于 Linux x86-64、Python 3.12。

```bash
python3.12 -m venv .venv
.venv/bin/pip install uv
.venv/bin/uv pip install -r requirements-gpu.txt
git clone --filter=blob:none --sparse https://github.com/albertan017/LLM4Decompile runs/upstream
git -C runs/upstream sparse-checkout set train/colossalai_llm4decompile
git -C runs/upstream checkout 85b364bf093eb2ee4f3687cfe38a203fca89f23e
```

## 数据制备与历史实验设计

数据、模型和评测路径见 [prepare.py](prepare.py)。以下为数据制备命令。已有缓存时无需执行。

需要 Linux x86-64、Python 3.10+、GCC、objdump、bubblewrap、libseccomp、prlimit。读取本地分片优先使用 PyArrow，离线后备仅支持本批文件的 Zstd V1 平坦字符串列。训练需要支持所用 GPU 的 CUDA PyTorch、Transformers、datasets、ColossalAI。显卡应能使用 BF16。

```bash
mkdir -p runs
python3 prepare.py >runs/prepare.log 2>&1
python3 cache.py
python3 -m unittest -v
python3 evaluate.py --self-test
```

已有 runs/pairs.jsonl 时跳过制备。请勿与正在写 runs/pairs.tmp 的进程重复启动制备。旧脚本 schedule.py 会使用两张卡并运行其他实验，本次单卡验证不使用该入口。

## 数据与实验

- 原始 178 片共 885,074 条。使用函数体去注释、变量标识符按出现顺序编号后的哈希去重，并排除与评测参考实现同哈希的函数。这是近似去重，可能过度合并，无法保证排除所有语义近似样本。参考实现只用于去重和测试工具自检。
- 每个候选函数独立编译，按哈希在 GCC O0 到 O3 中固定选一个。使用通用标准库头文件，跳过无法独立编译、内联汇编和含预处理指令等样本。objdump 取目标函数，省略指令字节、行首地址和空白，保留指令、跳转目标、立即数、注释和重定位。训练用目标文件与评测用已链接程序仍有地址和外部调用符号的差异。
- 原名和改名后都不超过 4096 token 才入选。训练只对源代码和 EOS 计算因果交叉熵。按长度分批后打乱，单轮全参数，微批 2，累积 16，末尾不足一组之处按实际权重归一。AdamW 峰值学习率 2e-5，预热 3%，余弦衰减，梯度裁剪 1.0。
- base 使用原始函数名和标准损失。alias 在函数名只出现一次且无冲突时同步将汇编符号和 C 函数名改成 func0，减少对有语义函数名的依赖。evidence 给类型、运算符、控制流和数值所在 token 加权 1.6 倍，用 max(0.2,min(1,6×(有效指令行数+2)/目标 token 数)) 降低优化后可见信息较少的样本权重。both 同时启用两项。上述系数为初始假设，长源码也可能是有价值的复杂算法，需按优化级别比较。
- 评测读取本地 GCC HumanEval-Decompile，164 题各四个优化级别。每条贪心生成最多 1024 个新 token，附固定标准库头和测试程序，在隔离环境中编译运行。报告每级通过率和全部 656 条通过率。与其他实现比较前需对齐编译选项、头文件和生成设置。自检用参考源码，不能作为模型结果。

## 本次离线验证

```bash
python3 prepare.py --limit 4096 --out runs/pilot.jsonl
python3 train.py --cpu-smoke --pairs runs/pilot.jsonl
python3 train.py --cpu-smoke --pairs runs/pilot.jsonl --variant both
```

4,096 个候选编译出 2,173 对，其中 2,139 对在两种命名下均可完整输入。CPU 仅对第一个样本做一次 FP32 全参数 AdamW 更新，检查全部参数有梯度且输出层权重改变，不保存检查点。自检 164/164 通过。此项自检不代表模型 pass@1。

## 全量数据结果

本次制备已完成。可在仓库根目录执行 `sha256sum -c SHA256SUMS` 校验本机的 runs/ 产物。原始数据和二进制缓存不纳入 Git。缓存元数据保存在 runs/tokens.json。改动 train.py、prepare.py、分词器或重新生成数据后，执行 `python3 cache.py` 重建。

414,390 个去重过滤后的候选中有 216,985 个编译配对成功。两个版本取共同长度上限后保留 213,642 个，每组 6,677 次优化器更新。各级别 O0、O1、O2、O3 分别为 53,558、53,436、53,658、52,990。改名组实际改名 204,525 条。原名下有 56,555 条样本的置信权重小于 1。

| 实验 | 输入及目标 token | 目标 token 含 EOS |
| --- | ---: | ---: |
| base、evidence | 142,474,583 | 29,292,937 |
| alias、both | 138,815,482 | 28,823,077 |

四种配置的缓存都已完整读回，核对长度、起止标记和 token 总数，并抽查标签和权重。CPU 验证使用本机已有的 PyTorch 2.8.0+cpu 和 Transformers 4.55.4。

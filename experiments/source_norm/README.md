# H · DeepSeek-Coder-6.7B-Instruct 源码和汇编同步归一化

[五组真实的改名前后对照](EXAMPLES.md) · [归一化实现](normalize.py) · [训练入口](run.py) · [配对比较](compare.py)

## 实验问题

保持原始模型、样本集合、编译产物、提示模板和训练超参数一致，比较同步改名和原名的反编译通过率。由于汇编的符号也随源码改变，实验衡量两侧同步改名的整体效果。序列长度随改名变化，长度分桶与动态微批中的样本组合也会相应变化。

| 对照 | 官方 AT&T | 本机 GCC AT&T |
| --- | ---: | ---: |
| 原名 ds67i-full | 331/656（50.46%） | 332/656（50.61%） |
| 同步改名 | 338/656（51.52%） | 344/656（52.44%） |

[逐题配对统计](../../results/source-norm-comparison.json)显示两套评测净增 7 条和 12 条，95% 区间均包含零。清理权重后，在原工作区用 `python3 retrain.py ds67i-norm --gpu 0` 独立重训。

## 变换规则

- 使用 libclang 的标准声明和源码字节位置识别每个符号。参数、变量和自定义函数分别按声明顺序编号为 `argN`、`varN`、`funcN`，从 0 开始。函数指针保留变量或参数身份。不同作用域的同名声明分别编号。
- 结构体、联合体、类型别名、字段、枚举和枚举值分别使用 `structN`、`unionN`、`typeN`、`fieldN`、`enumN`、`itemN`。跳过与保留标识符冲突的编号。
- 保留头文件中的声明、libc 与 libm 导出的函数名以及编译器内建函数。保留注释、字符串、字符、整型和浮点字面量、数组维度和初始化数据。
- 汇编从源码的同一张符号表取名，替换入口、带偏移的目标、直接调用及重定位中的具名符号。保留指令、地址、偏移、节名和寄存器。编译器内联或把库调用替换为其他符号时，保留真实编译产物。
- Clang 无法解析、符号有歧义、改名后编译检查失败或超过 4096 token 时，汇编与源码一起回退到原始对。独立检查覆盖字面量、符号位置及 GCC 语法，无法证明所有程序执行语义相同。

## 本轮数据

213,642 条中，208,728 条源码发生改名，202,766 条汇编也发生改名。701 条源码有 func1。其余 4,914 条保持原始配对，其中 3,991 条未通过改名后的 Clang 检查，589 条初次解析失败，172 条存在间接位置，23 条映射有歧义，37 条超长，102 条未发生变化。独立 GCC 语法检查没有新增失败。[分词统计和缓存摘要](../../results/source-norm-data.json)

## 复现

在仓库根目录运行。使用原始实验的 `runs/pairs.jsonl`、`runs/original.bin`、`runs/tokens.json` 及两套评测输入。环境沿用根目录说明的 `.venv-extra`，另装 `libclang==18.1.1`，系统提供 GCC 和 nm。CPU 预处理无需占用显卡。

```bash
set -e
python3 -m pip --python .venv-extra install libclang==18.1.1
.venv-extra/bin/python -m experiments.source_norm.test_normalize
.venv-extra/bin/python -m experiments.source_norm.transform 20
.venv-extra/bin/python -m experiments.source_norm.check
.venv-extra/bin/python -m experiments.source_norm.gcc_check
RAYON_NUM_THREADS=12 .venv-extra/bin/python -m experiments.source_norm.data
.venv-extra/bin/python -m experiments.source_norm.data --finalize
.venv-extra/bin/python -m experiments.source_norm.check --training
.venv-extra/bin/python -u -m experiments.source_norm.run ds67i 0
```

最后一条命令先等待 GPU 0 之前的 IQuest 控制器释放锁，再等 GPU 连续空闲 30 秒。默认微批上限 4，填充后每微批最多 4096 token，目标有效批量 32，沿用基线按 8 条分组后打乱，第 429 步为 26 条，最后一步为 16 条，其余每步 32 条。全量训练一个 epoch，共 6677 次更新。沿用 Liger、BF16 工作权重、FP32 主权重、分块 AdamW、梯度检查点、seed 42、峰值学习率 2e-5、200 步预热、余弦降至 2e-6。仅对源码与 EOS 计算损失。显存不足时沿用基线的微批上限 1 重试逻辑。

## 产物和判读

所有产物在 `runs/source_norm/`。训练之前逐条核对原名输入和目标 token，仅纳入原实验的 213,642 条样本。`selection.jsonl` 保存样本键与处理状态，`joint.json` 保存统计和数据摘要。训练输出和断点单独存放在 `ds67i-full/`，重复执行训练入口时检查数据摘要并恢复断点。

训练后自动执行官方和本机 GCC 两轮 HumanEval。两套原始评测汇编都使用 `<func0>:` 入口，沿用原始提示和贪心解码。每套 164 题 × O0 至 O3，每题每档只生成一次。复算对照表可运行以下命令。

```bash
.venv-extra/bin/python -m experiments.source_norm.compare
```

`comparison.json` 分别列出原始判定与严格复验，按题号和优化等级配对统计新增通过、退步与净变化。以官方汇编严格复验为主要指标，本机结果作为复核。采用固定随机种子，按 164 个题号有放回抽样 10,000 次，每题四档共同抽取，给出通过率差的 95% 百分位区间。区间覆盖零时应保留不确定性。该区间只反映题目抽样变化，单个训练种子无法估计重复训练的波动。

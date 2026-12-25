# ExeBench 汇编到 C 的单卡实验

工作目录为本仓库根目录。数据、基础权重和基准路径见 [prepare.py](prepare.py)。默认框架路径是本机 DecIR 中的 colossal_llama。使用指定上游版本时，将 COLOSSAL_FRAME 设为 LLM4Decompile/train/colossalai_llm4decompile 的绝对路径，目录下应有 colossal_llama/dataset/loader.py。当前实现复用它的 DataCollatorForSupervisedDataset 和 ColossalAI Booster，训练循环独立实现。没有核对本地副本与上游的版本一致性。

## 运行

需要 Linux x86-64、Python 3.10+、GCC、objdump、bubblewrap、libseccomp、prlimit。读取本地分片优先使用 PyArrow，离线后备仅支持本批文件的 Zstd V1 平坦字符串列。训练需要支持所用 GPU 的 CUDA PyTorch、Transformers、datasets、ColossalAI。显卡应能使用 BF16。

```bash
mkdir -p runs
python3 prepare.py >runs/prepare.log 2>&1
python3 cache.py
python3 -m unittest -v
python3 evaluate.py --self-test
python3 schedule.py
```

已有 runs/pairs.jsonl 时跳过制备。请勿与正在写 runs/pairs.tmp 的进程重复启动制备。调度器每两秒检查前两张卡，无计算进程、利用率为零、显存占用低于 512 MiB 连续 30 秒才启动，按 UUID 只暴露一张卡。每个任务训练完立即在同卡评测。日志、模型、预测位于 runs/实验名/。done 表示权重已保存，evaluated 表示评测结束。失败时停止派发后续任务。中途训练失败重启从原始权重开始。更换数据或配置需换用新的输出目录，避免沿用完成标志。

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

4,096 个候选编译出 2,173 对，其中 2,139 对在两种命名下均可完整输入。CPU 仅对第一个样本做一次 FP32 全参数 AdamW 更新，检查全部参数有梯度且输出层权重改变，不保存检查点。自检 164/164 通过。GPU 训练和模型 pass@1 尚未验证。

## 全量数据结果

本次制备已完成。可在仓库根目录执行 `sha256sum -c SHA256SUMS` 校验本机的 runs/ 产物。原始数据和二进制缓存不纳入 Git。已有有效缓存时，GPU 环境可直接执行 `python3 schedule.py`。缓存元数据保存在 runs/tokens.json。改动 train.py、prepare.py、分词器或重新生成数据后，执行 `python3 cache.py` 重建。

414,390 个去重过滤后的候选中有 216,985 个编译配对成功。两个版本取共同长度上限后保留 213,642 个，每组 6,677 次优化器更新。各级别 O0、O1、O2、O3 分别为 53,558、53,436、53,658、52,990。改名组实际改名 204,525 条。原名下有 56,555 条样本的置信权重小于 1。

| 实验 | 输入及目标 token | 目标 token 含 EOS |
| --- | ---: | ---: |
| base、evidence | 142,474,583 | 29,292,937 |
| alias、both | 138,815,482 | 28,823,077 |

四种配置的缓存都已完整读回，核对长度、起止标记和 token 总数，并抽查标签和权重。单卡环境尚缺 CUDA 设备映射、CUDA 版 PyTorch、ColossalAI 和 datasets。CPU 验证使用本机已有的 PyTorch 2.8.0+cpu 和 Transformers 4.55.4。

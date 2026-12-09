# 成员 B 交接 · GPT-2 Small 的层间 LoRA 秩分配

将本包的 `outputs/` 合入项目根目录下已有的同名目录。运行命令时，工作目录为仓库根目录，Python 环境沿用成员 A 的项目环境。新增入口是 `outputs/run_rank_allocation.py`，可以直接运行。

## 给成员 C 的实验设置

浅、中、深分别指第 1–4、5–8、9–12 个 Transformer block。代码下标从 0 开始。每个 block 的四个投影共用同一个秩，且该层 `alpha = rank`，使 LoRA 增量的缩放恒为 1。

| 命令中的方案 | 浅层秩 | 中层秩 | 深层秩 | 12 层秩之和 | LoRA 参数 | 可训练参数总数 |
|---|---:|---:|---:|---:|---:|---:|
| `uniform`，A 的对照 | 4 | 4 | 4 | 48 | 589,824 | 591,360 |
| `shallow` | 8 | 2 | 2 | 48 | 589,824 | 591,360 |
| `middle` | 2 | 8 | 2 | 48 | 589,824 | 591,360 |
| `deep` | 2 | 2 | 8 | 48 | 589,824 | 591,360 |

三个新方案分别在 `outputs/rank_configs/` 中给出完整的 12 个秩值。程序也支持逐层指定秩：新增一份同目录 JSON，使 `name` 与文件名一致，`block_ranks` 包含 12 个正整数且总和为 48，然后将该名称传给 `--scheme`。团队预定的正式对照使用表中的三种新方案。

以每个 block 的输入、输出维数计算，LoRA 增加的参数为下表中的系数乘以该层的秩 r。

| 实际投影 | 输入维数 | 输出维数 | LoRA 参数 |
|---|---:|---:|---:|
| `attn.c_attn`，合并 Q、K、V | 768 | 2,304 | 3,072 × r |
| `attn.c_proj`，注意力输出 | 768 | 768 | 1,536 × r |
| `mlp.c_fc`，MLP 扩展 | 768 | 3,072 | 3,840 × r |
| `mlp.c_proj`，MLP 压缩 | 3,072 | 768 | 3,840 × r |

每个 block 共 12,288 × r 个 LoRA 参数。12 层合计 12,288 × 48 = 589,824，加上二分类头的 768 × 2 = 1,536 个权重，总数为 591,360。程序在 PEFT 注入后读取实际模块、张量形状和可训练标志，核对这个结果。

## 先检查，再正式训练

正式训练需要仓库的 `outputs/baseline-full-seed42/config.json`、`outputs/data-model-manifest.json`、`outputs/model-gpt2/` 和 `outputs/sst2-fixed/`。模型权重和分词器使用 A 固定的 `openai-community/gpt2` 版本 `607a30d783dfa663caf39e06633721c8d4cfcd7e`。仓库 README 给出了获取权重的命令。针对同一环境，可以先用以下命令在四种方案上做短程检查。输出目录取一个尚未使用的名称。

```powershell
python outputs/check_rank_allocation.py --device cuda --assets outputs --baseline-audit outputs/baseline-full-seed42/parameter-audit.json --output outputs/rank-check-local
```

这个检查只从固定训练划分读取两条文本，依次检查分类头初始化、注入前后 logits、冻结参数、梯度更新、保存和重载。若只想离线检查模块实现，可省略 `--assets outputs`。此时会创建随机初始化的完整 GPT-2 Small，并使用固定的合成 token。

正式训练从 A 实际使用的配置继承数据、随机种子初始化顺序、优化器、学习率、预热、批量大小、BF16 精度和模型选择规则。三个新方案各使用 42、43、44 三个种子。单独启动一次训练的例子：

```powershell
python outputs/run_rank_allocation.py --scheme shallow --seed 42
```

正式结果写入 `outputs/rank-shallow-seed42/`。如果已经单独完成这一次，在批量运行时跳过它。要在一个新的实验环境中依次启动全部九次对照，可运行：

```powershell
foreach ($scheme in 'shallow','middle','deep') {
    foreach ($seed in 42,43,44) {
        python outputs/run_rank_allocation.py --scheme $scheme --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "训练中止：$scheme，seed=$seed" }
    }
}
```

一次完整训练含 3 轮、22,704 个优化器步骤。每轮在 6,735 条内部验证样本上评估；先按准确率、再按较低损失、最后按较早轮次选出最佳模型。成员 C 在四种方案和模型选择结果固定后，再按团队计划统一评估 872 条保留样本。

## 中断恢复与结果定位

已经保存至少一轮完整训练状态时，可用同一方案、同一种子和原运行目录恢复。首轮尚未留下完整状态时，用新的 `--output` 名称重新开始。

```powershell
python outputs/run_rank_allocation.py --scheme shallow --seed 42 --resume
```

程序检查保存的配置与此次命令是否一致。完整轮次之后多写的逐步日志会保存在 `interrupted-after-STEP-*.jsonl`，活动日志从已提交的步数继续记录。正常完成后，按下表取用文件。

| 文件 | 内容 |
|---|---|
| `config.json` | 实际 12 层秩和 alpha、种子、训练设置及来源 |
| `parameter-audit.json` | 与 A 一致的模块、参数量和初始输出记录 |
| `rank-allocation-audit.json` | 48 个模块实际使用的 rank、alpha、缩放、矩阵形状和可训练标志 |
| `training.jsonl`、`history.json` | 逐步训练日志和逐轮内部验证结果 |
| `results.json` 中的 `best_adapter` | 相对于该运行目录的最佳适配器路径 |

## 加载最佳适配器

显式指定本机的基础权重目录，并由 PEFT 一起恢复 LoRA 和分类头。以下示例在 CPU 上预测一条文本。把 `run` 换成要读取的方案和种子。

```python
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

root = Path("outputs")
run = root / "rank-shallow-seed42"
best = json.loads((run / "results.json").read_text(encoding="utf-8"))["best_adapter"]
adapter = run / best
tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
base = AutoModelForSequenceClassification.from_pretrained(
    root / "model-gpt2", num_labels=2, local_files_only=True
)
base.config.pad_token_id = tokenizer.pad_token_id
base.config.use_cache = False
model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
inputs = tokenizer(
    ["I enjoyed the movie."], return_tensors="pt", padding=True,
    truncation=True, max_length=128, pad_to_multiple_of=8
)
with torch.inference_mode():
    prediction = model(**inputs).logits.argmax(dim=-1).item()
print(["negative", "positive"][prediction])
```

<!-- locked-runtime:start -->
## 本机使用 A 的锁定软件环境复核

本次另用 Python 3.14.3 和 A 锁定的 56 个依赖包完成复核。显卡为 NVIDIA GeForce RTX 3060 Laptop GPU，A 的原机为 RTX 5060 Laptop。固定输入及发布归档的校验值全部通过。

- **训练入口。** 统一、浅层、中层和深层四种方案分别用相同三个真实训练批次完成 3 次 CUDA BF16 优化。每个方案均有 97 个可训练张量更新，149 个冻结张量的摘要保持一致。重载后的最大 logits 绝对差为 0。
- **与 A 原机对照。** 统一秩 seed 42 前三步的学习率有 3/3 步完全一致，训练损失有 0/3 步完全一致，损失最大绝对差为 1.8485751。逐步浮点数保存在 `receipt.json`。
- **已训练模型。** 用 A 的三个最佳 checkpoint 重新评估全部 6,735 个内部验证样本。共 20,205 次分类，其中 20,205 次和归档相同。下表按种子列出结果。

| 种子 | 准确率 | Macro-F1 | 与归档预测不同的样本数 |
|---|---:|---:|---:|
| 42 | 91.9079% | 0.918025 | 0 |
| 43 | 92.0416% | 0.919325 | 0 |
| 44 | 91.9376% | 0.918292 | 0 |

**同机核对原始代码和新入口。** 在上述锁定软件环境和同一显卡上，以 seed 42 分别运行 A 归档的原始脚本和 B 的统一秩入口。两份程序的初始分类头、初始可训练权重、注入前后输出和前三步完整训练轨迹均逐项相同。三个批次的输入、logits、损失、裁剪后梯度和更新后的权重全部吻合。A 的原始脚本本次重跑与 A 原机的历史记录比较，三步损失中有 0/3 步完全一致，最大绝对差为 1.8485751。完整记录见 `a-b-uniform-equivalence.json`。

本节原始报告、输入输出哈希和 48 个模块的实测结果见 `outputs/rank_checks/locked-runtime/`。后文的 `fixed-assets/` 保留此前在另一套软件环境上的独立记录。两次完整内部验证均使用 A 已保存的模型，B 新增训练方案只做短程检查。

<!-- locked-runtime:end -->

## 使用 A 的真实数据和权重核验

工程验收使用 A 发布的 `v0.1-baseline` 交接包。已核对归档 SHA-256 及其中 17 项输入，包括 GPT-2 Small 预训练权重、分词器、参数配置和 SST-2 划分。训练集有 60,543 条，内部验证集有 6,735 条。872 条最终评估样本留给成员 C。下文涉及的日志均可在 `outputs/rank_checks/fixed-assets/` 查到。

| 检查 | 实际执行 | 结果与记录 |
|---|---|---|
| 资产和运行环境 | 核对归档、模型、数据指纹、软件版本和 GPU 精度 | 17 项输入通过，软件版本存在差异。预检文件中的 `blocked` 表示与 A 锁定环境尚有差异。详见 `preflight.json` |
| 数据划分逐条比对 | 将训练与内部验证共 67,278 条样本的原始行号、顺序、文本和标签与 A 的交接资料比对 | 全部行号顺序、文本和标签一致。两集合的行号交集和完全相同的文本数均为 0，合集恰好对应原 67,349 行扣除 A 删除的 71 行。见 `fixed-split-coverage.json` |
| 四种方案的短程训练 | 统一秩及三种非均匀秩各走正式训练入口，使用种子 42、CUDA BF16、批量 8 和原预热日程。在相同的三个真实批次上各执行 3 次 AdamW 步骤 | 每种方案有 97 个可训练张量发生更新，149 个冻结张量的哈希保持一致；重载后 logits 的最大绝对差为 0。见 `summary.json` 和各方案的 `rank-allocation-audit.json` |
| 同机比较 A、B 的统一秩入口 | 在本机分别执行 A 归档的原始 seed 42 脚本和 B 的 `--scheme uniform`，跟踪同样的三个真实批次 | 初始分类头、初始可训练权重、输入、输出、逐步损失、裁剪后的梯度和每步更新后的权重全部一致。见 `a-b-uniform-equivalence.json` |
| 跨机器的统一秩训练轨迹 | 将本机统一秩的前三步与 A 原机归档日志对照 | 3 步学习率全部一致，3 步训练损失均有差异。A 第一步损失为 2.061320，本机为 1.621424。原日志未保存初始分类头和逐批输入指纹，差异原因尚不能确定。见 `reference-comparison.json` |
| 已归档模型的推理复核 | 加载 A 在种子 42、43、44 下保存的三个第 3 轮最佳适配器，各自在完整的 6,735 条内部验证样本上做 FP32 推理 | 共 20,205 次类别预测，与 A 逐条相同。按归档顺序核对，各种子的标签、准确率和 Macro-F1 均一致；各次平均损失与原值的绝对差至多约 1.66 × 10⁻⁸。见 `validation-replay.json` |

原预热日程的第一步学习率为 0。第三步产生了全部 48 个 LoRA A、48 个 LoRA B 和分类头的非零梯度。每种方案的 `probe-steps.jsonl` 收录三次更新后的观测；正式入口的 `training.jsonl` 保留前两条原始记录，第三次更新后探针主动结束。每种方案只使用同样的 24 条训练样本。项目设定的完整训练为 22,704 步，本次短程结果用于判断实现能否交接。

本机使用 RTX 3060 Laptop、Python 3.12.4、PyTorch 2.7.1+cu118、Transformers 4.53.2、PEFT 0.17.1 和 Datasets 3.6.0。A 使用 RTX 5060 Laptop、Python 3.14.3、PyTorch 2.12.0.dev20260408+cu128、Transformers 5.24.0、PEFT 0.22.0 和 Datasets 5.2.0。成员 C 比较四种秩分配时，应使用一致的训练环境。若采用本机环境进行正式实验，应在该环境中同步重跑三种子的统一秩对照，并在结果中记录环境。

以上判断适用于观察到的前三次训练更新和已有模型的内部验证推理。A 自己的原始脚本在本机也产生相同的三步偏差。本机运行 B 的统一秩入口保留了这三步的原始训练行为。A 的归档保存了逐样本预测类别，没有逐样本原始 logits，因此跨机器推理复核以预测类别和汇总指标为准。

包内 `verification/` 保留了生成证据的脚本。从交接包根目录运行时，下面给出两条示例。将 `$assets` 和 `$release` 换成已有的 A 交接资料所在位置，输出文件使用新路径。第一条默认核对 A 的锁定环境，若在已核验的替代环境执行，显式添加 `--diagnostic` 并保留环境报告。

```powershell
$assets = 'D:\project\outputs'
$release = 'D:\project\LoRA_Baseline_Handoff.zip'
python verification/probe_fixed_training.py --assets $assets --code-dir outputs --release-archive $release --output D:\project\verify-b-ranks
python verification/replay_archived_validation.py --assets $assets --release-archive $release --report D:\project\validation-replay.json
```

## 使用合成输入核验工程细节

四种方案的逐模块实测数据见 `outputs/rank_checks/module-audit.csv`，共 192 行。每个方案的原始审计和短程训练记录位于 `outputs/rank_checks/<scheme>/`，逐步日志见 `short-training.jsonl`。统一秩的 48 个模块名和 97 个可训练张量名称及参数量，均已逐清单与 A 的 seed 42 归档核对，结果见 `uniform/comparison-to-A.json`。

四种方案在随机初始化的完整 GPT-2 Small 和合成输入上各完成 3 步 FP32 小批量优化。每种方案的 48 个 LoRA A、48 个 LoRA B 和分类头均发生更新，149 个冻结张量的训练前后哈希值一致。推理模式和可训练模式重载后的最大 logits 绝对误差均为 0。

另用正式入口在 CUDA BF16 下完成端到端检查。使用 12 层、隐藏维数 768 的随机模型、小词表、8 条合成训练样本及 4 条内部验证样本，分别跑通浅层偏重、统一秩和逐层交替秩方案。浅层偏重跑了 2 轮共 8 步，另一次在第 5 步后中断，再从第一轮末恢复。两次运行的逐步损失、梯度范数、学习率、验证预测、优化器状态，以及两轮各 97 个适配器和分类头张量均逐项一致。见 `outputs/rank_checks/production-entry-smoke.json`。


# 成员 A 基线记录

## 第 1 步｜本机环境检查（2026-11-24）

- 选择当前 Windows 电脑作为基线候选环境。
- CPU：AMD Ryzen 9 8940HX。Windows API 可见内存 15.80 GiB，检查时可用 4.77 GiB。C 盘剩余 131.60 GiB。
- GPU：NVIDIA GeForce RTX 5060 Laptop GPU，总显存 8151 MiB，检查时空闲 6491 MiB，计算能力 12.0。驱动 617.14，nvidia-smi 显示 CUDA UMD 13.4。
- 默认 Python 3.14.3。该解释器中 PyTorch 2.11.0+cpu、scikit-learn 1.8.0。未检测到 transformers、datasets、peft、accelerate。
- PyTorch 实测：torch.version.cuda = None，torch.cuda.is_available() = False。驱动已识别显卡，当前解释器的 Torch 为 CPU 构建。
- 检查方法：nvidia-smi、Get-PSDrive C、CPU 注册表信息、GlobalMemoryStatusEx、python --version、importlib.metadata、import torch 与 CUDA 查询。CIM 查询受限，使用替代接口。
- 基线草案：GPT-2 Small、SST-2、12 个 Transformer block 配置统一秩 r=4，Accuracy 为主指标。
- 建议：先尝试使用现有 Python 创建项目 venv，安装支持 sm_120 的官方 Windows CUDA PyTorch，再安装项目依赖。若依赖无法在 3.14 安装，再选 Python 3.12。环境验收需实测 CUDA 张量运算。
- 状态：本机硬件检查完成。CUDA 训练能力、实际显存峰值及训练耗时待验证。本步未安装软件或运行训练。

## 第 2 步｜PyTorch 安装包下载

- 下载官方 torch 2.12.0.dev20260408+cu128，Windows x64 / CPython 3.14。文件大小 2779060841 bytes。
- Wheel ZIP 可读，包含 METADATA。SHA-256：8F603EAC815DDAF0D0CAF0A11A89613E52DD1F94F219DF7C9430FB4A808E5FD3。
- 状态：已下载，待安装与 GPU 运算验证。

## 第 2 步续｜安装与 CUDA 验收

- 使用 Python 3.14.3 创建项目 .venv，在其中从已下载的 wheel 安装 torch 2.12.0.dev20260408+cu128 及 pip 依赖。
- 验收命令：` .venv\Scripts\python.exe -m pip check` 与 ` .venv\Scripts\python.exe work\verify_cuda.py`。
- pip check 通过。PyTorch 报告 CUDA 12.8，识别 RTX 5060 Laptop GPU，计算能力 (12, 0)，构建包含 sm_120。
- GPU 上 256×256 矩阵乘法和反向传播通过。脚本检查输出 256.0 及梯度 1/128。
- NumPy 尚未安装，导入时出现提示。项目数据与训练依赖及真实基线训练待后续步骤。

## 第 3 步｜基线依赖安装与联合验收

- 项目 .venv 中安装 numpy 2.5.5、transformers 5.24.0、datasets 5.2.0、peft 0.22.0、accelerate 1.16.0、scikit-learn 1.9.1 及其依赖。
- pip check 通过，全部核心库导入通过。原有 PyTorch nightly CUDA 12.8 可正常使用。
- 使用随机初始化的两层小型 GPT-2 分类模型，注入 r=4 LoRA，在 RTX 5060 上完成前向和反向传播，损失有限且 LoRA 参数得到非零梯度。
- Dataset 构建、accuracy_score 和 Accelerator CUDA 设备识别通过。
- 测试模型配置了词表范围内的 BOS/EOS ID，最终重跑通过。
- 交接文件：requirements-lock.txt 保存环境完整版本；verify_baseline_dependencies.py 为可复跑验收脚本；dependency-verification.txt 保存实测输出。
- 状态：基线依赖安装与检验完成。预训练 GPT-2、SST-2 下载及正式训练待下一步。小型随机模型验收仅验证接口和设备兼容性。

## 第 4 步｜模型下载与固定数据划分（2026-11-25）

- 下载 GPT-2 Small 预训练权重、配置和分词器，本地加载成功，确认 12 个 Transformer block。分类头新建，后续统一控制初始化。
- 模型 revision：607a30d783dfa663caf39e06633721c8d4cfcd7e。
- 数据 nyu-mll/glue / sst2，revision：bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c。下载与本地保存成功。
- 原始训练集 67349 条，用 random_state=42 按标签分层划分，10% 内部验证 6735 条。
- 检查发现训练与内部验证有 71 条完全相同文本，从训练集移除对应 71 行。最终训练 60543 条（负面 26773，正面 33770），内部验证 6735 条（负面 2978，正面 3757）。
- 官方 validation 872 条（负面 428，正面 444）保留作最终评估，各组参数和 checkpoint 只使用内部验证选择。论文需明确称其为官方验证集上的最终评估。
- 三个集合之间完全相同文本重叠数均为 0。此检查不保证片段或语义近似文本完全独立。
- sst2-fixed 为本地数据，sst2-split-indices.json 保存原始行号及移除行号。data-model-manifest.json 保存版本与统计，prepare_model_data.py 固定 revision 并可复跑。
- 本步完成，尚未进行正式微调或评估。

## 第 5 步｜统一秩 LoRA 搭建与小样本试跑（2026-11-25）

### 本步目的与方法

- 在本地预训练 GPT-2 Small 的全部 12 个 block 注入 LoRA。每个 block 固定四处：attn.c_attn（合并 QKV）、attn.c_proj、mlp.c_fc、mlp.c_proj。共 48 个适配模块。
- 同一 block 所有模块 r=4、alpha=4，alpha/r=1。LoRA dropout=0.05、bias=none。分类头 score 参与训练并随适配器保存，其余预训练参数冻结。
- LoRA 参数 589824，分类头 1536，总可训练参数 591360。程序断言每层模块数、参数总量、可训练参数名称均符合预期。
- 分词采用 GPT-2 tokenizer，右侧动态填充、EOS 作为 PAD、最大长度 128。分类读取最后一个非填充 token。长度上限为本次试跑选择，正式实验前需检查全训练集截断比例。
- 用种子 42 从固定训练集打乱抽 256 条，从内部验证集抽 128 条，保存原始 idx。试跑 20 个 batch、每批 8 条，实际处理 160 个训练样本。
- AdamW 学习率 2e-4、weight_decay=0.01，梯度裁剪 1.0，BF16 autocast，固定学习率。本步参数用于工程试跑，正式训练前再固定完整训练配置。

### 验收结果

- 初始零适配器的分类输出与同一个基础分类模型输出逐元素一致。
- 第一轮反向传播 LoRA B 有非零梯度，冻结参数无梯度。训练后 LoRA B 权重发生变化，损失和梯度均有限。
- 20 步训练段耗时 3.262 秒，PyTorch 峰值已分配显存 1175.31 MiB。耗时不含加载、分词、验证及保存，动态填充的小样本测量不能直接外推全量耗时或峰值。
- 内部验证子集 loss 从 5.4555 降至 1.1991，Accuracy 从 36.72% 到 38.28%，Macro-F1 从 0.2686 到 0.2958。训练步数少，指标用于记录工程试跑状态，正式效果尚待全量训练。
- 保存并从磁盘重新加载 LoRA 和分类头后，检验批次 logits 最大差值为 0。
- 完全未读取最终评估集进行模型评价。

### 交接材料与复跑

- run_baseline_pilot.py：基线小样本试跑入口。
- baseline-smoke/config.json、parameter-audit.json：配置与逐模块参数审计。
- baseline-smoke/training.jsonl、results.json、execution.log：逐步训练损失、实测结果与运行输出。
- baseline-smoke/adapter：保存的 LoRA 和分类头，以及 tokenizer。
- baseline-smoke/train-original-ids.json 与 validation-original-ids.json：本次抽样的官方 idx。
- 使用项目 .venv Python 运行 outputs/run_baseline_pilot.py。复跑时指定 --output 为新的文件夹名，防止混淆已有记录。
- 下一步：检查全训练集 token 长度分布，确定正式训练步数、学习率和模型选择频率，实施完整统一秩基线。

## 第 6 步｜全量长度统计与正式训练配置草案（2026-11-25）

- 使用与试跑相同的本地 GPT-2 tokenizer，以不截断方式统计全部训练集和内部验证集。脚本 inspect_token_lengths.py，统计 token-length-statistics.json。
- 训练 60543 条：中位数 9，均值 12.38，P95=32，P99=43，最大 65。上限 64 会截断 2 条，上限 96 或 128 均不截断。
- 内部验证 6735 条：中位数 9，均值 12.29，P95=32，P99=42，最大 63。上限 128 不截断。
- 建议保留 max_length=128、动态右填充、train/eval batch_size=8、BF16，沿用试跑设置。最终评估集未用于选择长度或其他超参数。
- 首次完整基线建议 seed=42、训练 3 轮，共 22704 次更新，每轮 7568 次，最后不足 8 条的批次仍保留。
- 统一 r=4、alpha=4、dropout=0.05、AdamW lr=2e-4、weight_decay=0.01、梯度裁剪 1.0。新增正式训练日程为 6% warmup（1363 步）加线性衰减。此学习率尚未完成搜索，作为初始配置。
- 每轮结束用完整内部验证集计算 loss、Accuracy、Macro-F1。按 Accuracy 最高选 checkpoint，同分按 loss 更低、再同分选更早的轮次。
- 正式训练从原始预训练模型重新初始化分类头与 LoRA。试跑保存的 adapter 不作为正式训练起点。
- baseline-full-proposed-config.json 保存具体配置，状态为待用户确认。首个种子完成后再安排其余种子。
- 试跑训练段 20 步约 3.26 秒，按相同速度外推 22704 步约 62 分钟，仅为排期估算，未计验证和保存，实际受批次长度及笔记本运行状态影响。
- 当前已完成统计和配置草案，完整训练尚未启动，待用户按逐步确认流程确认。

## 第 7 步｜首个种子完整统一秩基线训练完成（2026-11-25）

### 运行与配置

- 用户已确认完整训练配置，seed=42，从原始 GPT-2 Small 重新加载权重并初始化分类头和 LoRA。
- 训练 60543 条，每批 8 条，每轮 7568 步，完整训练 3 轮、22704 次更新。BF16 训练，FP32 内部验证。
- 训练参数沿用已确认草案，6%（1363 步）warmup 后线性衰减学习率。全量配置位于 baseline-full-seed42/config.json。
- 程序为 run_baseline_full.py，运行副本位于该结果文件夹。执行命令为项目 .venv 的 python.exe outputs/run_baseline_full.py。
- 训练参数实际共 591360 个，其中 LoRA 589824、分类头 1536。逐模块统计位于 parameter-audit.json。
- 每轮完整内部验证并保存适配器、分类头、tokenizer。latest-state.pt 保存最近完成轮次的优化器、scheduler、随机状态，可用相同命令追加 --resume 从最近完整轮次继续。

### 逐轮结果

| 轮次 | 训练平均 loss | 内部验证 loss | 内部验证 Accuracy | 内部验证 Macro-F1 |
| --- | --- | --- | --- | --- |
| 1 | 0.460362 | 0.289625 | 90.1262% | 0.899223 |
| 2 | 0.289787 | 0.284408 | 91.5219% | 0.914382 |
| 3 | 0.257683 | 0.260956 | 91.9079% | 0.918025 |

- 按已确认规则选择第 3 轮。最佳适配器和分类头位于 baseline-full-seed42/epoch-3/adapter。
- 运行耗时 2578.88 秒（约 42.98 分钟），包含训练、验证、checkpoint 和重新加载核验，不含最初分词与模型加载。
- 全程 PyTorch 峰值已分配显存 1226.10 MiB（约 1.20 GiB），包含此程序的训练、验证和重载阶段。此值与 nvidia-smi 总显存占用口径不同。

### 验收与交接

- 22704 条训练记录连续，每轮 7568 步，全部 loss 和梯度范数有限。初始 LoRA 输出与基础分类模型一致，冻结参数无梯度，LoRA B 梯度检查通过。
- 使用保存的逐轮标签和预测独立重算 Accuracy 与 Macro-F1，与记录全部一致。
- 最佳 checkpoint 重新加载后与保存前检验批次 logits 差值为 0。
- results.json 保存最终摘要，history.json / epoch-metrics.csv 保存逐轮指标，training.jsonl 保存全部更新日志，execution.log 为运行输出，completion-audit.json 为完整性审计。
- 预训练模型和数据文件位于 outputs/model-gpt2 与 outputs/sst2-fixed，固定划分和版本见已有清单。成员 B 应复用同一数据划分及训练、模型选择配置，改变层间秩分配。
- 本次完成的是 seed=42 单次完整基线。其余种子训练待后续步骤。官方 validation 留作最终评估集，本次未在该集合上评价模型。
- 论文中的 91.91% 应标注为“内部验证集、seed=42 的准确率”；均值与标准差、最终评估指标尚待后续实验。

## 第 8 步｜种子 43、44 顺序训练及三种子汇总（2026-11-25）

- 用户确认后，先完整训练 seed=43，完成与核验通过后启动 seed=44。
- 为现有训练入口增加可选 --seed 参数，复用相同训练逻辑。各次运行保存实际脚本副本和独立配置，seed=42 原始运行脚本仍保存在原结果目录。
- 核验了三个配置除 seed 外所有字段一致，数据版本清单一致，均为统一 r=4、3 轮、22704 次更新、591360 个可训练参数。
- 执行入口为项目 .venv Python 运行 outputs/run_baseline_repeats.py。单次命令为 outputs/run_baseline_full.py --seed 43 --output baseline-full-seed43，种子 44 对应替换这两个值。

| 种子 | 最佳轮次 | 内部验证 Accuracy | 内部验证 Macro-F1 | 运行耗时（分钟） | 最佳模型路径（相对 outputs） |
| --- | --- | --- | --- | --- | --- |
| 42 | 3 | 91.9079% | 0.918025 | 42.98 | baseline-full-seed42/epoch-3/adapter |
| 43 | 3 | 92.0416% | 0.919325 | 21.90 | baseline-full-seed43/epoch-3/adapter |
| 44 | 3 | 91.9376% | 0.918292 | 16.87 | baseline-full-seed44/epoch-3/adapter |

- Accuracy 平均值 91.9624%，样本标准差 0.0702 个百分点。简写为 91.96% ± 0.07 个百分点。
- Macro-F1 平均值 0.918547，样本标准差 0.000687。
- 标准差使用跨三个训练种子的样本标准差，ddof=1。先按各次内部验证 Accuracy 选择最佳轮次，再用未四舍五入指标计算汇总。
- 新增两次训练运行耗时合计 38.77 分钟，口径同 seed=42。实际运行速度较首次运行更快。
- 三个种子全部训练日志步数连续，loss 和梯度范数有限；逐轮预测独立重算 Accuracy、Macro-F1 与报告一致；最佳 checkpoint 选择规则核验通过。
- 种子 43、44 的保存/重新加载检查均通过，检验批次 logits 最大差值均为 0。
- baseline-three-seed-summary.json 保存未舍入的逐次结果、均值与标准差；baseline-three-seed-summary.csv 保存逐次结果。各结果目录包含 configuration、逐轮指标、训练日志、执行日志、最佳模型、可恢复训练状态和审计结果。
- baseline-repeat-progress.json 记录本次顺序任务完成。baseline-full-seed43 与 baseline-full-seed44 的 completion-audit.json 为各次审计记录。
- 当前统一秩基线的三种子训练与内部验证汇总已完成。成员 B 应复用 seeds=[42,43,44]、固定数据划分、模块位置、缩放规则、训练日程和 checkpoint 选择规则，分别对照其他层间秩分配。
- 论文应明确上述数值来自 6735 条内部验证集，并用于选择 checkpoint。最终评估集指标仍待所有实验配置固定后统一计算。


## 第 9 步｜基线完整交接包（2026-11-25）

- 用户要求整合可复跑代码、依赖、处理后数据、索引、配置、参数统计、三种子结果日志及最佳模型，并安排其余四位组员。
- 完整包目录为 LoRA_Baseline_Handoff，压缩包为 LoRA_Baseline_Handoff.zip。保留 outputs 与 work 层级，训练脚本的相对路径保持可用。
- 包含 GPT-2 预训练权重、固定数据正式文件、PyTorch 官方下载链接、依赖版本、试跑记录、三种子全部轮次与训练状态。
- README.md 说明安装、复跑、加载、文件位置、数据和结果口径；TEAM_TASKS.md 给出 B 分配实现、C 实验与统一评估、D 方法与文献、E 结果与论文整合的具体交付。
- 新增 setup_environment.ps1 和 verify_handoff.py。安装脚本通过语法检查，交接包模型与数据在已有验证环境中实际加载检查通过。新设备安装还需下载固定版本的其他依赖。
- 交接依赖清单将原始 torch 绝对路径改为固定版本，原清单另存 requirements-original.txt；安装脚本从官方仓库下载对应版本。
- 交接版顺序执行入口增加 --audit-only，便于复核已有结果。已保存运行脚本快照保持原样。
- 固定数据正式 Arrow 文件与样本索引核验通过，三种子日志与指标重算通过，三个最佳模型在内部验证首批 8 条样本的预测均与原记录一致。
- checksums.json 记录载荷文件路径、大小、SHA-256，handoff-verification.json 为整包检查结果。清单与检查报告自身属于校验元数据，文件清单不纳入这两项；可再生 __pycache__ 也不纳入包。
- 当前汇总为内部验证结果。最终评估集包含在包内，按既定流程留到实验配置固定后统一使用。

## 交接包更新｜按用户要求移除 PyTorch 安装包

- 从整合文件夹移除 wheel，README 与安装脚本改为官方固定版本下载链接，附 SHA-256。
- 历史下载和安装步骤保留为实际操作记录。
- 同步重建校验清单、验收报告与 ZIP 包。

from pathlib import Path
import csv
r=Path.cwd();o=r/'outputs/member-c-results'
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def summary(p):
 lines=['| 方案 | Accuracy 均值 ± 样本标准差 | Macro-F1 均值 ± 样本标准差 |','|---|---:|---:|']
 for x in rows(p):lines.append(f"| {x['scheme']} | {float(x['accuracy_mean_percent']):.4f}% ± {float(x['accuracy_sample_std_percentage_points']):.4f} 个百分点 | {float(x['macro_f1_mean']):.6f} ± {float(x['macro_f1_sample_std']):.6f} |")
 return '\n'.join(lines)
def diff(p):
 data=rows(p);lines=['| 方案 | seed 42 | seed 43 | seed 44 |','|---|---:|---:|---:|']
 for s in ['shallow','middle','deep']:lines.append('| '+s+' | '+' | '.join(f"{float(x['accuracy_difference_percentage_points']):+.4f}" for x in data if x['scheme']==s)+' |')
 return '\n'.join(lines)
text='''# 成员 C 交接 · 九次对照训练、结果整理和统一最终评估

本文件记录 C 在 A 的基线和 B 的层间秩分配实现基础上完成的工作。命令均从项目根目录执行，路径相对于项目根目录。九次新训练均已完成；四方案全部三个种子的最佳 checkpoint 已完成统一最终评估。原始配置、代码快照、日志、预测与模型均保留。

## 完成范围与前置验收

- 合入 B 的训练代码及 shallow、middle、deep 配置，建立项目独立 `.venv` 环境。
- 使用 Python 3.14.3 和 A 锁定的 56 个依赖，检查依赖兼容性及 CUDA 前向、反向计算。
- 下载 A 指定 revision 的 GPT-2 权重与分词器；新提供的 A 原交接包中 141 个文件全部通过其 SHA-256 清单校验。
- 核对当前项目的数据划分、原始索引和三种子基线日志、配置与指标；三个已选模型在内部验证首批八条上的预测各有 8/8 与归档一致。
- 四方案均通过 FP32 工程检查，以及正式训练入口下三个真实批次的 CUDA BF16 检查。每方案有 97 个可训练张量更新、149 个冻结张量保持不变，保存重载后的输出最大绝对差为 0。
- 完成三个新方案各三个种子，共九次正式训练；复用 A 的三次统一秩结果，形成四方案对照。
- 完成内部验证汇总、论文图表、冻结记录、12 个 checkpoint 的统一最终评估和效率记录。

原包与工作项目的核对发现 94 个文件仅换行格式不同，另有 README 内容差异及一个缺失的说明文件；没有把工作项目全部文件宣称为与原包逐字节相同。详细证据位于 `work/member-c-acceptance/`。

## 固定实验设置

| 项目 | 设置 |
|---|---|
| 基础模型 | GPT-2 Small，`openai-community/gpt2` |
| 预训练 revision | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| 任务 | SST-2 二分类 |
| 数据 | 训练 60,543；内部验证 6,735；最终评估 872 |
| 随机种子 | 42、43、44 |
| batch size | 训练及评估均为 8；梯度累积 1 |
| 训练 | 3 轮，每轮 7,568 步，共 22,704 步 |
| 优化 | AdamW，lr=2e-4，weight_decay=0.01，梯度裁剪 1.0 |
| 日程 | 6% warmup（1,363 步），线性衰减 |
| 精度 | 训练 CUDA BF16；内部验证及最终评估 FP32，无 autocast |
| 输入 | max_length=128，右侧动态填充至 8 的倍数，EOS 兼作 PAD |
| LoRA | dropout=0.05，每层 alpha/r=1；同时训练分类头 |
| 可训练参数 | LoRA 589,824 + 分类头 1,536 = 591,360 |

| 方案 | 第 1–4 层 rank | 第 5–8 层 rank | 第 9–12 层 rank |
|---|---:|---:|---:|
| uniform | 4 | 4 | 4 |
| shallow | 8 | 2 | 2 |
| middle | 2 | 8 | 2 |
| deep | 2 | 2 | 8 |

每个 block 的 `attn.c_attn`、`attn.c_proj`、`mlp.c_fc`、`mlp.c_proj` 使用同一 rank。四方案总预算相同。每次独立初始化预训练模型、分类头和 LoRA，沿用 A 的初始化顺序。

每轮仅在内部验证集上选模型：先取 Accuracy 最大，再取 loss 最低，最后选更早轮次。全部 12 次运行选出的最佳轮次均为第 3 轮。最终评估集不参与 checkpoint 选择。

## 内部验证结果

下表来源为 `outputs/member-c-results/summary-display.csv`。三个种子的标准差均采用样本标准差 `ddof=1`，从未舍入值计算。

'''+summary(o/'summary-display.csv')+'''

相对同种子 uniform 的 Accuracy 差值，单位为百分点；来源为 `outputs/member-c-results/differences.csv`。

'''+diff(o/'differences.csv')+'''

全部 36 份逐轮内部验证预测已经重新计算 Accuracy 和 Macro-F1，核对了标签顺序及 12 次模型选择，均通过。证据见 `step3-audit.json`。

## 冻结与最终评估

冻结清单位于 `outputs/member-c-results/freeze/freeze-manifest.json`，包含最终配置、代码快照、模型与数据文件校验值，以及 12 个最佳 checkpoint 路径。原候选清单另存为 `freeze-proposal-original.json`。

当前冻结授权来自本聊天用户“冻结了吧，做到最后”的确认，记录于 `user_authorization`。没有代填 B/D/E 的个人确认；这些个人确认状态仍为 pending。交接时应如实说明这一确认来源。

冻结后统一加载全部 12 个既定 checkpoint，在 SST-2 官方 validation 的 872 条样本上进行 FP32 评估，batch size=8，保存每个模型的标签、预测、样本索引与指标。这里的“最终评估”是项目保留评估集，不是 SST-2 官方隐藏 test。

'''+summary(o/'final-evaluation/summary.csv')+'''

最终评估相对同种子 uniform 的 Accuracy 差值，单位为百分点：

'''+diff(o/'final-evaluation/differences.csv')+'''

12 个 checkpoint 共完成 10,464 次分类；全部保存的预测重新计算 Accuracy 和 Macro-F1 后与指标文件一致。见 `final-evaluation/completion-audit.json`。评估使用时间、清单哈希、设备和运行信息见 `evaluation-record.json`。最终评估后没有修改实验设置；后续若修改或再次调参，必须记录该评估集的使用过程并在论文中说明。

内部验证浅层偏重均值最高，最终评估深层偏重均值最高。两组结果都应报告。三种子与有限评估样本不足以支持普遍优势或统计显著性的结论。

## 交付物与结果定位

| 路径 | 内容 |
|---|---|
| `outputs/rank-shallow-seed42/` 等九个目录 | shallow、middle、deep × seeds 42/43/44 的完整正式运行 |
| 每次运行的 `config.json` 与脚本快照 | 实际配置和当次代码 |
| `parameter-audit.json`、`rank-allocation-audit.json` | 参数预算、模块 rank、alpha 与冻结情况 |
| `training.jsonl`、`history.json`、逐轮 predictions JSON | 逐步日志、逐轮验证指标及预测 |
| `epoch-N/adapter/`、`latest-state.pt` | 模型、分类头与最近完整轮次恢复状态 |
| `results.json` | 最佳轮次、最佳模型路径、指标、耗时、显存与重载检查 |
| `outputs/member-c-results/per-seed.csv` | 四方案三种子内部验证表，附来源路径 |
| `summary-display.csv`、`differences.csv` | 内部验证均值、标准差及逐种子差值 |
| `figures/` | 验证曲线、最佳模型比较、逐种子差值图，PNG/PDF/SVG及源CSV |
| `figures/sources.json`、`figure-manifest.json` | 原始文件路径与哈希、图注及绘图环境 |
| `freeze/` | 冻结清单、12个模型路径表与确认来源 |
| `final-evaluation/` | 最终评估逐样本预测、指标、三张CSV表、最终对比图和审计 |
| `efficiency.csv`、`efficiency-notes.txt` | 统一计时范围、设备与限制说明 |
| `run-interruption-record.json` | 九次运行日志连续性和中断恢复证据 |

表中未带前缀的汇总文件均位于 `outputs/member-c-results/`。

## 复现与恢复

训练环境使用项目 `.venv`。完整安装说明见 A 的 README；本机环境已安装并验证。不要在已有批次运行时重复启动训练。

```powershell
# 顺序启动九次训练，跳过已完成项
.\\.venv\\Scripts\\python.exe outputs/run_member_c.py

# 单独启动一次训练
.\\.venv\\Scripts\\python.exe outputs/run_rank_allocation.py --scheme shallow --seed 42

# 从最近完整轮次恢复同一运行
.\\.venv\\Scripts\\python.exe outputs/run_rank_allocation.py --scheme shallow --seed 42 --resume

# 复算内部验证指标与汇总
.\\.venv\\Scripts\\python.exe outputs/summarize_member_c.py

# 统一最终评估：先检查冻结状态及输入文件哈希
.\\.venv\\Scripts\\python.exe outputs/evaluate_member_c_final.py
```

当前已有全部正式结果，顺序入口会跳过已完成项。若需要从头复跑，使用单次入口的 `--output` 指定新的目录名，例如 `--output rerun-shallow-seed42`，保留原结果；自定义复跑目录不会自动纳入默认汇总，需要相应调整汇总入口。

最终评估脚本为保护首次评估记录，在 `final-evaluation/` 已存在时拒绝覆盖。复跑时应在脚本副本中指定新输出目录，并保留复跑原因、配置和使用记录。

绘图独立使用本机 Anaconda Python 3.13.5 / Matplotlib 3.10.0，未修改锁定训练环境：

```powershell
& C:/ProgramData/anaconda3/python.exe outputs/plot_member_c.py
& C:/ProgramData/anaconda3/python.exe outputs/plot_member_c_final.py
```

图表数据、路径哈希与图注随图交付，所有数字以 CSV/JSON 的未舍入数值为准。原始冻结候选生成入口是 `outputs/prepare_member_c_freeze.py`；已冻结后不要直接重跑覆盖正式清单，如需新版本应先保留现有清单。

## 中断、计时与设备限制

九次正式训练日志均连续覆盖 step 1–22,704，未发现 `interrupted-after-*.jsonl` 尾部归档。没有发现中断证据，但仅凭这些文件不能独立证明从未重启。最初隐藏批次启动未生成正式运行，随后执行批次成功启动，此情况已写入运行记录。

恢复按 B 的入口规则：有完整轮次状态时恢复；第一轮尚未保存完整状态时应保留失败目录，使用新目录重新训练。恢复时未提交的日志尾部会归档保存。

效率表统一读取 `results.json` 的 `elapsed_training_validation_checkpoint_seconds`：包含训练循环、逐轮验证、保存与最终重载检查，不包括初始模型和数据准备。计时边界未显式同步 CUDA，因此属于脚本端墙钟记录；显存为 PyTorch 峰值已分配显存，不是整机全部GPU占用。

A 的基线在 RTX 5060 Laptop 上训练；C 的九次新方案在 RTX 5080 Laptop 上训练，均使用锁定软件版本。不能根据跨设备耗时直接判断某种秩分配更快。未持续采集温度、功耗、其他程序占用或接电状态，不能声称所有运行负载完全一致；硬件差异也可能影响训练数值。

## 提供给论文成员的说明

区分内部验证和最终评估两类表格。内部验证用于模型选择，最终872条只在冻结授权后统一评估；三种子的标准差描述训练随机性，并非置信区间。报告参数预算、数据精确去重的限制、模型任务规模、静态分组粒度、种子数量及超参数搜索范围。所有结论应对应已完成的实验，不将小幅均值差异表述为已证明的普遍提升。
'''
(r/'MEMBER_C_HANDOFF.md').write_text(text,encoding='utf-8-sig')
print('Created MEMBER_C_HANDOFF.md:',len(text),'characters')

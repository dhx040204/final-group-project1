from pathlib import Path
import csv,json
r=Path.cwd();o=r/'outputs/member-c-results';p=r/'MEMBER_C_HANDOFF.md'
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def link(p,label=None):
 return f'[{label or p.name}](<{p.relative_to(r).as_posix()}>)'
lines=['','## 最终交付结果与文件直达','', '以下链接相对于本 Markdown 所在的项目根目录；交接时应保留目录结构。最终评估共 12 个模型、10,464 条预测，指标复算通过。','', '### 最终评估：全部种子','', '| 方案 | 种子 | Accuracy | Macro-F1 | 指标文件 | 标签与预测 | 最佳模型 |','|---|---:|---:|---:|---|---|---|']
for x in readcsv(o/'final-evaluation/per-seed.csv'):
 s=x['scheme'];seed=x['seed'];base=o/'final-evaluation';adapter=r/x['checkpoint']
 lines.append(f"| {s} | {seed} | {float(x['accuracy'])*100:.4f}% | {float(x['macro_f1']):.6f} | {link(base/f'{s}-seed{seed}-metrics.json')} | {link(base/f'{s}-seed{seed}-predictions.json')} | {link(adapter,'adapter目录')} |")
lines+=['','### 九次运行与 A 基线来源','','| 方案 | 种子 | 运行目录 | 结果与配置 | 逐轮指标 |','|---|---:|---|---|---|']
for s in ['uniform','shallow','middle','deep']:
 for seed in [42,43,44]:
  run=r/'outputs'/(f'baseline-full-seed{seed}' if s=='uniform' else f'rank-{s}-seed{seed}')
  lines.append(f"| {s} | {seed} | {link(run,run.name)} | {link(run/'results.json')} / {link(run/'config.json')} | {link(run/'history.json')} |")
lines+=['','### 表格、审计与复现文件','','| 文件 | 用途 |','|---|---|']
items=[(o/'final-evaluation/summary.csv','最终评估均值与样本标准差'),(o/'final-evaluation/per-seed.csv','最终四方案三种子完整表'),(o/'final-evaluation/differences.csv','最终逐种子百分点差值'),(o/'final-evaluation/evaluation-record.json','评估时间、设置、冻结清单哈希与设备'),(o/'final-evaluation/completion-audit.json','最终预测指标复核'),(o/'per-seed.csv','内部验证逐种子表与数据来源'),(o/'summary-display.csv','内部验证均值与样本标准差'),(o/'differences.csv','内部验证逐种子差值及双方来源'),(o/'step3-audit.json','36份逐轮预测复核'),(o/'freeze/freeze-manifest.json','正式冻结清单和全部模型路径、哈希'),(o/'freeze/checkpoint-list.csv','12个最佳模型路径表'),(o/'freeze/freeze-manifest.sha256','冻结清单校验值'),(o/'efficiency.csv','逐次耗时、GPU和显存'),(o/'efficiency-notes.txt','效率比较口径与限制'),(o/'run-interruption-record.json','中断与恢复记录'),(o/'figures/sources.json','内部验证图的原始来源和哈希'),(o/'figures/figure-manifest.json','内部验证图注和环境'),(o/'final-evaluation/figure-sources.json','最终图的数据来源和图注')]
items += [(r/'outputs'/n,desc) for n,desc in [('run_member_c.py','九次训练顺序入口'),('run_rank_allocation.py','单次训练入口'),('summarize_member_c.py','内部验证结果复算'),('evaluate_member_c_final.py','统一最终评估'),('plot_member_c.py','内部验证绘图'),('plot_member_c_final.py','最终结果绘图')]]
for f,desc in items:
 assert f.exists(),f
 lines.append(f'| {link(f)} | {desc} |')
lines+=['','### 论文图表预览与导出','', '图中误差线为三个种子的样本标准差（ddof=1），不是置信区间。全部图同时提供 PNG、PDF、SVG。','']
for folder,name,title in [(o/'figures','validation-curves','内部验证曲线'),(o/'figures','best-checkpoint-comparison','内部验证最佳模型对比'),(o/'figures','paired-differences','内部验证逐种子差值'),(o/'final-evaluation','final-comparison','最终评估对比')]:
 lines += [f'**{title}**','', ' / '.join(link(folder/f'{name}.{ext}',ext.upper()) for ext in ['png','pdf','svg']),'',f'![{title}](<{(folder/f"{name}.png").relative_to(r).as_posix()}>)','']
lines+=['### 结果解释','', '内部验证浅层偏重均值最高；最终评估深层偏重 Accuracy 均值为 91.9343%，统一秩为 91.7431%，平均差为 +0.1911 个百分点。最终三种子差值依次为 +0.2294、+0.3440、0.0000 个百分点。该观察不构成统计显著性证明，且统一秩基线与新方案训练GPU不同。论文应同时报告内部验证与最终评估，保留这些限制。','']
s=p.read_text(encoding='utf-8-sig');marker='\n## 最终交付结果与文件直达';s=s.split(marker)[0];p.write_text(s+'\n'.join(lines),encoding='utf-8-sig');print('Updated',p)

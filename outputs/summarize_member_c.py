"""Recompute C step 3 from archived predictions; no model inference."""
import json,csv,statistics,math
from pathlib import Path
from sklearn.metrics import accuracy_score,f1_score
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'member-c-results'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write_csv(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
 rows=[]; audit=[]; reference_labels=None
 for scheme in ['uniform','shallow','middle','deep']:
  for seed in [42,43,44]:
   run=ROOT/(f'baseline-full-seed{seed}' if scheme=='uniform' else f'rank-{scheme}-seed{seed}')
   r=read(run/'results.json'); history=read(run/'history.json')
   assert r['status']=='complete' and r['total_steps']==22704
   best=max(history,key=lambda x:(x['validation']['accuracy'],-x['validation']['loss'],-x['epoch']))
   assert r['best_epoch']==best['epoch']
   for epoch in history:
    p=run/f"epoch-{epoch['epoch']}-validation-predictions.json"; data=read(p)
    labels,preds=data['labels'],data['predictions']; assert len(labels)==len(preds)==6735
    if reference_labels is None: reference_labels=labels
    assert labels==reference_labels
    metrics={'accuracy':accuracy_score(labels,preds),'macro_f1':f1_score(labels,preds,average='macro')}
    for k,v in metrics.items():
     assert math.isclose(v,epoch['validation'][k],abs_tol=1e-12)
     if epoch['epoch']==best['epoch']: assert math.isclose(v,r['best_internal_validation'][k],abs_tol=1e-12)
    audit.append(dict(source=str(p.relative_to(ROOT.parent)),status='pass',**metrics))
   m=r['best_internal_validation']
   rows.append(dict(scheme=scheme,seed=seed,best_epoch=best['epoch'],accuracy=m['accuracy'],accuracy_percent=100*m['accuracy'],macro_f1=m['macro_f1'],source=str((run/'results.json').relative_to(ROOT.parent)),best_adapter=str((run/r['best_adapter']).relative_to(ROOT.parent))))
 aggregates=[]; diffs=[]
 for scheme in ['uniform','shallow','middle','deep']:
  group=[x for x in rows if x['scheme']==scheme]
  aggregates.append(dict(scheme=scheme,n_seeds=3,accuracy_mean_percent=100*statistics.mean(x['accuracy'] for x in group),accuracy_sample_std_percentage_points=100*statistics.stdev(x['accuracy'] for x in group),macro_f1_mean=statistics.mean(x['macro_f1'] for x in group),macro_f1_sample_std=statistics.stdev(x['macro_f1'] for x in group)))
  for x in group:
   base=next(b for b in rows if b['scheme']=='uniform' and b['seed']==x['seed'])
   diffs.append(dict(scheme=scheme,seed=x['seed'],accuracy_difference_percentage_points=100*(x['accuracy']-base['accuracy']),scheme_source=x['source'],baseline_source=base['source']))
 write_csv('per-seed.csv',rows); write_csv('summary-display.csv',aggregates); write_csv('differences.csv',diffs)
 (OUT/'step3-audit.json').write_text(json.dumps(dict(status='pass',runs=12,epoch_prediction_files=36,split='internal validation only',sample_count=6735,std_definition='sample standard deviation, ddof=1',checks=audit),indent=2))
 lines=['C 第三步：内部验证结果汇总','数据：固定内部验证集 6,735 条；不是最终评估结果。','三个预定种子 42、43、44；标准差使用 ddof=1。','每次按 Accuracy 最大、loss 最低、轮次最早选择 checkpoint。','已复算全部 36 份逐轮预测，核对标签顺序、指标和 12 次模型选择，全部通过。','','方案 | Accuracy 均值 ± 标准差（%，标准差为百分点） | Macro-F1 均值 ± 标准差']
 for a in aggregates: lines.append(f"{a['scheme']} | {a['accuracy_mean_percent']:.4f} ± {a['accuracy_sample_std_percentage_points']:.4f} | {a['macro_f1_mean']:.6f} ± {a['macro_f1_sample_std']:.6f}")
 lines+=['','相对统一秩 Accuracy 差值（百分点）：方案 | seed42 | seed43 | seed44']
 for scheme in ['shallow','middle','deep']: lines.append(scheme+' | '+' | '.join(f"{d['accuracy_difference_percentage_points']:+.4f}" for d in diffs if d['scheme']==scheme))
 lines+=['','浅层偏重的内部验证均值最高，三个种子差值均为正；三种子和单任务结果不足以证明普遍优势或统计显著性。','统一秩沿用 A 的 RTX 5060 Laptop 基线，新方案使用 RTX 5080 Laptop；软件版本锁定，硬件差异仍是比较限制。','逐种子结果来源见 per-seed.csv；差值的双方来源见 differences.csv；复核证据见 step3-audit.json。','复现：在项目根目录执行 .\\.venv\\Scripts\\python.exe .\\outputs\\summarize_member_c.py','最终评估与正式冻结尚未进行。']
 (OUT/'step3-report.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
 print('\n'.join(lines))
if __name__=='__main__': main()

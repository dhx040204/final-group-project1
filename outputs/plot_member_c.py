"""Create publication figures from archived validation data (no inference)."""
import json,csv,statistics,hashlib,platform
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'member-c-results'/'figures'; OUT.mkdir(exist_ok=True)
SCHEMES=['uniform','shallow','middle','deep']; COLORS=['#566573','#0072B2','#D55E00','#009E73']
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def csvout(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rel(p):return str(p.relative_to(ROOT.parent)).replace('\\','/')
rows=[];sources=[];records=[];best=[]
for scheme in SCHEMES:
 for seed in [42,43,44]:
  run=ROOT/(f'baseline-full-seed{seed}' if scheme=='uniform' else f'rank-{scheme}-seed{seed}')
  h=run/'history.json'; result=read(run/'results.json')
  for p in [h,run/'results.json']:
   sources.append(dict(path=rel(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
  for e in read(h):rows.append(dict(scheme=scheme,seed=seed,epoch=e['epoch'],accuracy_percent=100*e['validation']['accuracy'],macro_f1=e['validation']['macro_f1'],validation_loss=e['validation']['loss'],source=rel(h)))
  best.append(dict(scheme=scheme,seed=seed,accuracy_percent=100*result['best_internal_validation']['accuracy'],macro_f1=result['best_internal_validation']['macro_f1'],source=rel(run/'results.json')))
  if scheme!='uniform':
   logs=[json.loads(x) for x in (run/'training.jsonl').read_text().splitlines()]
   assert [x['step'] for x in logs]==list(range(1,22705))
   tail=list(run.glob('interrupted-after-*.jsonl'));log=ROOT/'member-c-results'/f'{scheme}-seed{seed}.log';text=log.read_text(encoding='utf-8',errors='replace')
   starts=text.count('"status": "training"')
   records.append(dict(scheme=scheme,seed=seed,status=result['status'],training_log_rows=len(logs),steps_contiguous=True,interrupted_tail_files=[rel(x) for x in tail],evidence='No interrupted-tail archive found; continuous 1..22704 log. Absence does not independently prove no restart.',execution_log=rel(log),training_log=rel(run/'training.jsonl'),gpu=result.get('gpu'),elapsed_seconds=result['elapsed_training_validation_checkpoint_seconds']))
csvout('validation-curves.csv',rows);csvout('best-checkpoints.csv',best)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
def save(fig,name,data,caption):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=300)
 plt.close(fig)
 manifests.append(dict(figure=name,formats=['png','pdf','svg'],data=data,caption=caption,source_manifest='sources.json'))
manifests=[]
fig,axes=plt.subplots(1,3,figsize=(12,3.5))
for ax,key,title in zip(axes,['accuracy_percent','macro_f1','validation_loss'],['Validation accuracy (%)','Validation Macro-F1','Validation loss']):
 for scheme,color in zip(SCHEMES,COLORS):
  means=[];stds=[]
  for epoch in [1,2,3]:
   values=[x[key] for x in rows if x['scheme']==scheme and x['epoch']==epoch];means.append(statistics.mean(values));stds.append(statistics.stdev(values))
  ax.errorbar([1,2,3],means,yerr=stds,label=scheme,color=color,marker='o',capsize=3)
 ax.set(xlabel='Epoch',ylabel=title,xticks=[1,2,3]);ax.grid(alpha=.2)
axes[0].legend();fig.tight_layout()
save(fig,'validation-curves','validation-curves.csv','Internal validation (n=6,735). Points: mean across seeds 42/43/44; error bars: sample SD (ddof=1).')
fig,axes=plt.subplots(1,2,figsize=(9,3.6))
for ax,key,label in zip(axes,['accuracy_percent','macro_f1'],['Best-checkpoint accuracy (%)','Best-checkpoint Macro-F1']):
 for i,(scheme,color) in enumerate(zip(SCHEMES,COLORS)):
  v=[x[key] for x in best if x['scheme']==scheme];ax.errorbar(i,statistics.mean(v),yerr=statistics.stdev(v),color=color,fmt='o',capsize=5)
  ax.scatter([i-.08,i,i+.08],v,color=color,alpha=.5,s=18)
 ax.set(xticks=range(4),xticklabels=SCHEMES,ylabel=label);ax.grid(axis='y',alpha=.2)
fig.tight_layout();save(fig,'best-checkpoint-comparison','best-checkpoints.csv','Selected checkpoints on internal validation. Large point: mean; error bar: sample SD; small points: individual seeds. Hardware differs between A baseline and C runs.')
fig,ax=plt.subplots(figsize=(7,3.6));diff=[]
for i,(scheme,color) in enumerate(zip(SCHEMES[1:],COLORS[1:])):
 values=[]
 for seed in [42,43,44]:
  v=next(x['accuracy_percent'] for x in best if x['scheme']==scheme and x['seed']==seed)-next(x['accuracy_percent'] for x in best if x['scheme']=='uniform' and x['seed']==seed)
  values.append(v);diff.append(dict(scheme=scheme,seed=seed,difference_percentage_points=v))
 ax.plot([42,43,44],values,'o-',color=color,label=scheme)
ax.axhline(0,color='gray',linestyle='--');ax.set(xlabel='Seed',ylabel='Accuracy difference vs uniform (percentage points)',xticks=[42,43,44]);ax.legend();ax.grid(alpha=.2);fig.tight_layout()
csvout('paired-differences.csv',diff);save(fig,'paired-differences','paired-differences.csv','Same-seed accuracy differences on internal validation; zero denotes equal accuracy. No significance claim.')
(OUT/'sources.json').write_text(json.dumps(sources,indent=2));(OUT/'figure-manifest.json').write_text(json.dumps(dict(figures=manifests,python=platform.python_version(),matplotlib=matplotlib.__version__,baseline_gpu='RTX 5060 Laptop (A)',new_runs_gpu='RTX 5080 Laptop (C)',final_evaluation='not performed'),indent=2))
(OUT.parent/'run-interruption-record.json').write_text(json.dumps(dict(runs=records,scope='nine formal C runs',initial_launch_note='First hidden batch launch produced no run; foreground tool-managed batch launched successfully. No interruption archive found in nine formal runs.'),indent=2))
print('Created',len(manifests),'figures in',OUT)


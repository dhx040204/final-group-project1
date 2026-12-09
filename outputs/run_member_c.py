"""Sequential C experiments. Re-run this file to resume committed epochs."""
import os,json,subprocess,sys,time,csv,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONUNBUFFERED='1')
summary=ROOT/'member-c-results'; summary.mkdir(exist_ok=True)
def save(name,value):
 p=summary/name; t=p.with_suffix('.tmp'); t.write_text(json.dumps(value,indent=2),encoding='utf-8'); t.replace(p)
def collect():
 rows=[]; differences=[]; aggregates=[]
 for scheme in ['uniform','shallow','middle','deep']:
  group=[]
  for seed in [42,43,44]:
   folder=ROOT/(f'baseline-full-seed{seed}' if scheme=='uniform' else f'rank-{scheme}-seed{seed}')
   if not (folder/'results.json').exists(): continue
   result=json.loads((folder/'results.json').read_text()); m=result['best_internal_validation']
   row=dict(scheme=scheme,seed=seed,best_epoch=result['best_epoch'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],source=str(folder/'results.json'),best_adapter=str(folder/result['best_adapter']))
   rows.append(row); group.append(row)
   base=json.loads((ROOT/f'baseline-full-seed{seed}/results.json').read_text())['best_internal_validation']['accuracy']
   differences.append(dict(scheme=scheme,seed=seed,accuracy_difference_percentage_points=100*(m['accuracy']-base)))
  if len(group)==3:
   aggregates.append(dict(scheme=scheme,accuracy_mean=statistics.mean(x['accuracy'] for x in group),accuracy_sample_std=statistics.stdev(x['accuracy'] for x in group),macro_f1_mean=statistics.mean(x['macro_f1'] for x in group),macro_f1_sample_std=statistics.stdev(x['macro_f1'] for x in group)))
 for name,data in [('per-seed.csv',rows),('differences.csv',differences),('summary.csv',aggregates)]:
  if data:
   with (summary/name).open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
 save('checkpoint-candidates.json',{'status':'awaiting_team_freeze','evaluation_split':'internal_validation','runs':rows})
 return len(rows)
if __name__=='__main__':
 try:
  for scheme in ['shallow','middle','deep']:
   for seed in [42,43,44]:
    run=ROOT/f'rank-{scheme}-seed{seed}'
    if (run/'results.json').exists() and json.loads((run/'results.json').read_text())['status']=='complete': continue
    cmd=[sys.executable,str(ROOT/'run_rank_allocation.py'),'--scheme',scheme,'--seed',str(seed)]
    if run.exists():
     if not (run/'latest-state.pt').exists(): raise RuntimeError(f'Incomplete first epoch requires preservation and a fresh directory: {run}')
     cmd.append('--resume')
    save('batch-status.json',dict(status='running',scheme=scheme,seed=seed,started=time.time(),command=cmd))
    with (summary/f'{scheme}-seed{seed}.log').open('a',encoding='utf-8') as log:
     subprocess.run(cmd,cwd=ROOT.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    collect()
  count=collect(); save('batch-status.json',dict(status='complete',completed_runs=count,final_evaluation='pending_team_freeze'))
 except Exception as e:
  save('batch-status.json',dict(status='failed',error=repr(e))); raise

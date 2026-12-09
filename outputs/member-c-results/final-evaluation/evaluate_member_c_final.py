"""Evaluate every frozen checkpoint on the untouched 872-example final split."""
import os,json,hashlib,csv,statistics,time,datetime,shutil
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ['HF_HUB_OFFLINE']='1'
ROOT=Path(__file__).resolve().parent; PROJECT=ROOT.parent; FREEZE=ROOT/'member-c-results/freeze'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def csvsave(p,rows):
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 import torch
 from datasets import load_from_disk
 from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding
 from peft import PeftModel
 from torch.utils.data import DataLoader
 from run_rank_allocation import evaluate
 manifest_path=FREEZE/'freeze-manifest.json';manifest=read(manifest_path);assert manifest['status']=='frozen'
 for item in manifest['assets']+[p for r in manifest['runs'] for p in r['configuration_and_code']+r['checkpoint_files']]:
  p=PROJECT/item['path'];assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==item['sha256'],p
 out=ROOT/'member-c-results/final-evaluation';out.mkdir(exist_ok=False)
 shutil.copy2(__file__,out/Path(__file__).name)
 record=dict(status='running',started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),split='final_eval',count=872,precision='float32, no autocast',batch_size=8,gpu=torch.cuda.get_device_name(),torch=torch.__version__,post_evaluation_setting_changes=[],runs=[])
 save(out/'evaluation-record.json',record)
 data=load_from_disk(str(ROOT/'sst2-fixed/final_eval'));assert len(data)==872
 tok=AutoTokenizer.from_pretrained(ROOT/'model-gpt2',local_files_only=True);tok.pad_token=tok.eos_token;tok.padding_side='right'
 encoded=data.map(lambda x:tok(x['sentence'],truncation=True,max_length=128),batched=True,remove_columns=[c for c in data.column_names if c!='label']);encoded=encoded.rename_column('label','labels')
 loader=DataLoader(encoded,batch_size=8,shuffle=False,collate_fn=DataCollatorWithPadding(tok,pad_to_multiple_of=8))
 rows=[]
 for run in manifest['runs']:
  base=AutoModelForSequenceClassification.from_pretrained(ROOT/'model-gpt2',num_labels=2,local_files_only=True);base.config.pad_token_id=tok.pad_token_id;base.config.use_cache=False
  model=PeftModel.from_pretrained(base,PROJECT/run['checkpoint_path'],local_files_only=True).cuda().eval()
  torch.cuda.synchronize();started=time.perf_counter();p=out/f"{run['scheme']}-seed{run['seed']}-predictions.json";m=evaluate(model,loader,p);torch.cuda.synchronize()
  predictions=read(p);assert predictions['labels']==list(data['label']);predictions['sample_indices']=list(data['idx']) if 'idx' in data.column_names else list(range(872));save(p,predictions)
  row=dict(scheme=run['scheme'],seed=run['seed'],best_epoch=run['best_epoch'],**m,accuracy_percent=100*m['accuracy'],inference_and_prediction_save_seconds=time.perf_counter()-started,checkpoint=run['checkpoint_path'],predictions=str(p.relative_to(PROJECT)))
  rows.append(row);save(out/f"{run['scheme']}-seed{run['seed']}-metrics.json",row);record['runs']=rows;save(out/'evaluation-record.json',record)
  del model,base;torch.cuda.empty_cache();print(run['scheme'],run['seed'],m,flush=True)
 summaries=[];diff=[]
 for scheme in manifest['schemes']:
  group=[r for r in rows if r['scheme']==scheme]
  summaries.append(dict(scheme=scheme,n_seeds=3,accuracy_mean_percent=100*statistics.mean(r['accuracy'] for r in group),accuracy_sample_std_percentage_points=100*statistics.stdev(r['accuracy'] for r in group),macro_f1_mean=statistics.mean(r['macro_f1'] for r in group),macro_f1_sample_std=statistics.stdev(r['macro_f1'] for r in group)))
  for r in group:
   b=next(x for x in rows if x['scheme']=='uniform' and x['seed']==r['seed']);diff.append(dict(scheme=scheme,seed=r['seed'],accuracy_difference_percentage_points=100*(r['accuracy']-b['accuracy'])))
 csvsave(out/'per-seed.csv',rows);csvsave(out/'summary.csv',summaries);csvsave(out/'differences.csv',diff)
 record.update(status='complete',finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),all_predeclared_checkpoints_evaluated=len(rows)==12);save(out/'evaluation-record.json',record)
if __name__=='__main__':main()

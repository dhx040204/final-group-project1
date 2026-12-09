"""Prepare a hash-bound experiment freeze proposal; team confirmation stays pending."""
import json,hashlib,csv,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'member-c-results'/'freeze';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def artifact(p):
 assert p.is_file(),p
 return dict(path=str(p.relative_to(ROOT.parent)).replace('\\','/'),bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
def main():
 runs=[];base=read(ROOT/'baseline-full-seed42/config.json')
 keys=['train_batch_size','eval_batch_size','epochs','learning_rate','weight_decay','scheduler','warmup_steps','max_length','precision','checkpoint_selection','total_optimizer_steps','target_modules','train_classifier','lora_dropout','gradient_accumulation_steps']
 for scheme in ['uniform','shallow','middle','deep']:
  for seed in [42,43,44]:
   folder=ROOT/(f'baseline-full-seed{seed}' if scheme=='uniform' else f'rank-{scheme}-seed{seed}')
   c=read(folder/'config.json');r=read(folder/'results.json');h=read(folder/'history.json')
   assert c['seed']==seed and r['status']=='complete'
   for k in keys:assert c[k]==base[k],(scheme,seed,k)
   best=max(h,key=lambda e:(e['validation']['accuracy'],-e['validation']['loss'],-e['epoch']))
   assert best['epoch']==r['best_epoch']
   adapter=folder/r['best_adapter'];assert adapter.resolve().is_relative_to(folder.resolve())
   weights=adapter/'adapter_model.safetensors';assert weights.is_file()
   sources=[folder/'config.json',folder/'results.json',folder/'history.json',folder/'parameter-audit.json',folder/'data-model-manifest.json',folder/'run_baseline_full.py' if scheme=='uniform' else folder/'run_rank_allocation.py']
   if scheme!='uniform':sources += [folder/'rank_allocation.py',folder/'rank_run_io.py',folder/'rank-allocation-audit.json']
   ranks=c.get('rank_allocation',{}).get('block_ranks',[c.get('rank',4)]*12);assert len(ranks)==12 and sum(ranks)==48
   runs.append(dict(scheme=scheme,seed=seed,block_ranks=ranks,best_epoch=best['epoch'],checkpoint_path=str(adapter.relative_to(ROOT.parent)).replace('\\','/'),checkpoint_absolute=str(adapter.resolve()),internal_validation=r['best_internal_validation'],gpu=r.get('gpu','see A environment record'),configuration_and_code=[artifact(p) for p in sources],checkpoint_files=[artifact(p) for p in sorted(adapter.iterdir()) if p.is_file()]))
 assets=[artifact(ROOT/'model-gpt2'/n) for n in ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt']]
 for split in ['train','validation','final_eval']:
  assets += [artifact(p) for p in sorted((ROOT/'sst2-fixed'/split).glob('*')) if p.is_file()]
 proposal=dict(schema_version=1,status='pending_team_confirmation',created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),team_confirmation={k:dict(status='pending',reviewer=None,confirmed_at=None) for k in ['B','D','E']},model_revision=read(ROOT/'data-model-manifest.json')['model_revision'],shared_settings={k:base[k] for k in keys},parameter_budget=dict(lora=589824,classifier=1536,total=591360),seeds=[42,43,44],schemes=['uniform','shallow','middle','deep'],evaluation_plan=dict(split='final_eval',sample_count=872,checkpoints=12,metrics=['accuracy','macro_f1','loss'],selection='use the already selected internal-validation checkpoint for every predeclared seed',predictions_and_labels='save for each checkpoint',status='not_started',gate='B/D/E confirmation must be recorded before final-evaluation inference'),hardware_caveat='A baseline: RTX 5060 Laptop; C new schemes: RTX 5080 Laptop. Locked software; hardware differs. Do not infer allocation speed gains from cross-device timings.',assets=assets,runs=runs)
 p=OUT/'freeze-manifest.json';p.write_text(json.dumps(proposal,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'freeze-manifest.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  freeze-manifest.json\n')
 with (OUT/'checkpoint-list.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=['scheme','seed','best_epoch','checkpoint_path']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in runs)
 (OUT/'TEAM_REVIEW.txt').write_text('第五步：冻结候选清单，待团队确认\n\nB：核对四方案秩、alpha/r=1、模块位置与参数预算，以及12个模型路径。\nD：核对方法描述与共享训练设置、选择规则一致。\nE：核对数据用途、种子、内部验证结果及硬件差异披露。\n\n各成员确认时记录姓名、时间、清单SHA-256以及意见。确认前不标记正式冻结，也不执行最终评估。\n候选清单已包含12次配置、代码快照、checkpoint及数据文件的路径和SHA-256。\n本次仅对最终评估数据文件计算校验值，未运行模型预测。\n如需修改候选设置，应生成新的清单并保留旧版，不覆盖确认依据。\n复现：.\\.venv\\Scripts\\python.exe outputs/prepare_member_c_freeze.py\n',encoding='utf-8-sig')
 print('PASS: 12 checkpoints and shared settings verified; pending B/D/E confirmation.')
if __name__=='__main__':main()

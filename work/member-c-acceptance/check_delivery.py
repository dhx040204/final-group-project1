from pathlib import Path
import json
r=Path.cwd();o=r/'outputs/member-c-results';issues=[];runs=[]
for s in ['shallow','middle','deep']:
 for seed in [42,43,44]:
  p=r/'outputs'/f'rank-{s}-seed{seed}'
  required=['config.json','results.json','history.json','training.jsonl','parameter-audit.json','rank-allocation-audit.json','latest-state.pt','run_rank_allocation.py','rank_allocation.py','rank_run_io.py']+[f'epoch-{e}-validation-predictions.json' for e in [1,2,3]]+[f'epoch-{e}/adapter/adapter_model.safetensors' for e in [1,2,3]]
  issues += [str(p/f) for f in required if not (p/f).is_file()]
  d=json.loads((p/'results.json').read_text(encoding='utf-8-sig'));runs.append((p.name,d['status'],d['total_steps']))
for f in ['per-seed.csv','summary-display.csv','differences.csv','step3-audit.json','run-interruption-record.json','efficiency.csv','efficiency-notes.txt','freeze/freeze-manifest.json','freeze/checkpoint-list.csv','final-evaluation/summary.csv','final-evaluation/per-seed.csv','final-evaluation/differences.csv','final-evaluation/completion-audit.json','final-evaluation/evaluation-record.json','figures/sources.json','figures/figure-manifest.json']:
 if not (o/f).is_file():issues.append(f)
freeze=json.loads((o/'freeze/freeze-manifest.json').read_text(encoding='utf-8-sig'));ev=json.loads((o/'final-evaluation/evaluation-record.json').read_text(encoding='utf-8-sig'));audit=json.loads((o/'final-evaluation/completion-audit.json').read_text(encoding='utf-8-sig'))
print(json.dumps(dict(runs=runs,missing=issues,freeze_status=freeze['status'],team_confirmation=freeze['team_confirmation'],user_authorization=freeze.get('user_authorization'),final_status=ev['status'],final_runs=len(ev['runs']),audit=audit,figures=len(list(o.rglob('*.pdf'))),handoff=(r/'MEMBER_C_HANDOFF.md').is_file()),ensure_ascii=False,indent=2))


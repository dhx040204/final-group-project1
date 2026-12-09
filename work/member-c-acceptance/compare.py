import pathlib,json,shutil
r=pathlib.Path.cwd(); src=r.parent/'LoRA_Baseline_Handoff'; out=r/'work/member-c-acceptance'
issues=json.loads((out/'integrity.json').read_text())['project']['issues']; result=[]
for row in issues:
 p=r/row['path']; q=src/row['path']
 if not p.exists(): result.append({'path':row['path'],'kind':'missing'}); continue
 a=p.read_bytes(); b=q.read_bytes()
 kind='newline_only' if a.replace(b'\r\n',b'\n')==b.replace(b'\r\n',b'\n') else 'content_difference'
 result.append({'path':row['path'],'kind':kind})
(out/'difference-analysis.json').write_text(json.dumps(result,indent=2))
from collections import Counter
print(Counter(x['kind'] for x in result)); print([x for x in result if x['kind']!='newline_only'])

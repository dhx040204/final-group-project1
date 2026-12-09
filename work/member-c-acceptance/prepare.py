import json,hashlib,shutil,pathlib
root=pathlib.Path.cwd(); source=root.parent/'LoRA_Baseline_Handoff'; out=root/'work/member-c-acceptance'
manifest=json.loads((source/'checksums.json').read_text(encoding='utf-8-sig'))
report={}
for label,base in [('handoff',source),('project',root)]:
 issues=[]
 for row in manifest['files']:
  p=base/row['path']
  if not p.is_file(): issues.append({'path':row['path'],'issue':'missing'}); continue
  if p.stat().st_size!=row['bytes'] or hashlib.file_digest(p.open('rb'),'sha256').hexdigest()!=row['sha256']: issues.append({'path':row['path'],'issue':'mismatch'})
 report[label]={'count':len(manifest['files']),'issues':issues}
(out/'integrity.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
for p in (root/'outputs').rglob('*'):
 if p.is_file() and (p.name in ['completion-audit.json','epoch-metrics.csv','baseline-repeat-progress.json','baseline-three-seed-summary.json','baseline-three-seed-summary.csv']):
  target=out/'backup'/p.relative_to(root); target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
shutil.copy2(source/'checksums.json',out/'checksums-original.json')

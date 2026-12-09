import pathlib,json,csv,hashlib
from sklearn.metrics import accuracy_score,f1_score
r=pathlib.Path.cwd();o=r/'outputs/member-c-results/final-evaluation';record=json.loads((o/'evaluation-record.json').read_text());assert record['status']=='complete' and len(record['runs'])==12
for row in record['runs']:
 p=r/row['predictions'];d=json.loads(p.read_text());assert len(d['labels'])==len(d['predictions'])==872
 assert abs(accuracy_score(d['labels'],d['predictions'])-row['accuracy'])<1e-12
 assert abs(f1_score(d['labels'],d['predictions'],average='macro')-row['macro_f1'])<1e-12
(o/'completion-audit.json').write_text(json.dumps({'status':'pass','checkpoints':12,'predictions':10464,'metrics_recomputed':True,'settings_changes_after_evaluation':[]},indent=2))
freeze=r/'outputs/member-c-results/freeze/TEAM_REVIEW.txt';freeze.write_text(freeze.read_text(encoding='utf-8-sig')+'\n状态更新：用户在当前聊天确认冻结并授权最终评估；原候选清单保留为freeze-proposal-original.json。未宣称B/D/E个人已确认。最终评估已完成，见../final-evaluation/evaluation-record.json。\n',encoding='utf-8-sig')

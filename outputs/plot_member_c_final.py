import csv,pathlib,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=pathlib.Path.cwd();out=r/'outputs/member-c-results/final-evaluation';rows=list(csv.DictReader((out/'summary.csv').open(encoding='utf-8-sig')))
fig,axes=plt.subplots(1,2,figsize=(9,3.7))
for ax,key,err,label in [(axes[0],'accuracy_mean_percent','accuracy_sample_std_percentage_points','Final accuracy (%)'),(axes[1],'macro_f1_mean','macro_f1_sample_std','Final Macro-F1')]:
 ax.errorbar(range(4),[float(x[key]) for x in rows],yerr=[float(x[err]) for x in rows],fmt='o',capsize=5,color='#0072B2');ax.set(xticks=range(4),xticklabels=[x['scheme'] for x in rows],ylabel=label);ax.grid(axis='y',alpha=.2)
fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(out/f'final-comparison.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
(out/'figure-sources.json').write_text(json.dumps({'data':'summary.csv','sha256':hashlib.sha256((out/'summary.csv').read_bytes()).hexdigest(),'caption':'Final evaluation on 872 official SST-2 validation examples. Mean and sample SD across seeds 42/43/44 (ddof=1). All 12 internally selected checkpoints evaluated. Baseline and new-scheme training GPUs differ.','prediction_sources':[x['predictions'] for x in json.loads((out/'evaluation-record.json').read_text())['runs']]},indent=2))

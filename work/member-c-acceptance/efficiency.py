import csv,json,pathlib,statistics
r=pathlib.Path.cwd();out=r/'outputs/member-c-results';rows=[]
for scheme in ['uniform','shallow','middle','deep']:
 for seed in [42,43,44]:
  folder=r/'outputs'/(f'baseline-full-seed{seed}' if scheme=='uniform' else f'rank-{scheme}-seed{seed}');d=json.loads((folder/'results.json').read_text())
  rows.append(dict(scheme=scheme,seed=seed,seconds=d['elapsed_training_validation_checkpoint_seconds'],minutes=d['elapsed_training_validation_checkpoint_seconds']/60,gpu=d.get('gpu','RTX 5060 Laptop (A documented)'),peak_allocated_MiB=d.get('peak_allocated_MiB'),status=d['status'],timing_scope='training loop + per-epoch validation + checkpoint saving + selected checkpoint reload check; excludes initial model/data preparation',source=str((folder/'results.json').relative_to(r))))
with (out/'efficiency.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'efficiency-notes.txt').write_text('计时按训练脚本 results.json 的 elapsed_training_validation_checkpoint_seconds 统一取值。范围包括训练、逐轮验证、保存及最后重载检查，不包括数据和初始模型准备。GPU 内核未在计时边界显式同步，因此属于脚本端墙钟记录。\nA基线和C新方案GPU不同，不用于跨设备速度优劣结论。所有运行均完成；未采集持续温度、功耗、其他进程占用或接电状态，不能声称运行负载完全相同。训练为BF16、batch_size=8、3轮。\n',encoding='utf-8-sig')

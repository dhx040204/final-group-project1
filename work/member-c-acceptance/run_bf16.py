import pathlib,sys
r=pathlib.Path.cwd(); p=r/'member_b_handoff/verification/probe_fixed_training.py'
s=p.read_text().replace('args.output.drive.upper() == "D:" and args.assets.drive.upper() == "D:"', 'args.output.is_relative_to(pathlib.Path.cwd()) and args.assets.is_relative_to(pathlib.Path.cwd().parent)')
sys.path.insert(0,str(p.parent))
sys.argv=[str(p),'--assets',str(r.parent/'LoRA_Baseline_Handoff/outputs'),'--code-dir',str(r/'outputs'),'--references',str(r.parent/'LoRA_Baseline_Handoff/checksums.json'),'--output',str(r/'outputs/member-c-bf16-check')]
exec(compile(s,str(p),'exec'),{'__name__':'__main__','__file__':str(p),'pathlib':pathlib})

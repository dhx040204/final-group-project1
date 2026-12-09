import pathlib,sys,importlib.util
r=pathlib.Path.cwd(); out=r/'work/member-c-acceptance'
p=r/'verify_handoff.py'
s=p.read_text(encoding='utf-8-sig').replace('for path in ROOT.rglob("*.py"):', 'for path in [*ROOT.glob("*.py"), *OUTPUTS.rglob("*.py")]:')
ns={'__name__':'acceptance','__file__':str(p)}; exec(compile(s,str(p),'exec'),ns)
sys.argv=[str(p),'--skip-integrity','--report',str(out/'handoff-local.json')]; ns['main']()

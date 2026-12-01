from pathlib import Path
import json,traceback,time
import matplotlib
matplotlib.use('Agg')
root=Path(__file__).resolve().parent
nb=json.loads((root/'deep-learning-fixed-team.ipynb').read_text())
ns={'__name__':'__notebook_verification__','LOCAL_WORK_DIR':str(root/'final_notebook_work')}
checks=[]
for i,c in enumerate(nb['cells']):
    if c['cell_type']!='code':continue
    start=time.time()
    try:
        exec(compile(''.join(c['source']),f'team_notebook_cell_{i}','exec'),ns)
        checks.append({'cell':i,'status':'passed','seconds':round(time.time()-start,2)})
    except Exception:
        checks.append({'cell':i,'status':'failed','traceback':traceback.format_exc()})
        (root/'notebook_verification.json').write_text(json.dumps(checks,indent=2))
        raise
(root/'notebook_verification.json').write_text(json.dumps(checks,indent=2))
print('FINAL NOTEBOOK VERIFIED',len(checks),'code cells',flush=True)

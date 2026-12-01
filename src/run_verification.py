from pathlib import Path
import os,json,time,traceback
import matplotlib
matplotlib.use('Agg')
ROOT=Path(__file__).resolve().parent
namespace={'__name__':'__cached_evaluation__','CACHE_INPUT':'/Users/mim/Downloads/mamunur_part1_handover (1).zip',
           'LOCAL_WORK_DIR':str(ROOT/('verification_no_leak_work' if os.environ.get('VERIFY_TEST_LABEL_INDEPENDENCE') else 'verification_work')),'ENABLE_LLM':False,'BOOTSTRAP_REPS':300}
exec(compile((ROOT/'cache_loader.py').read_text(),'cache_loader.py','exec'),namespace)
if os.environ.get('VERIFY_TEST_LABEL_INDEPENDENCE'):
    import numpy as np
    namespace['LABELS']=namespace['LABELS'].copy()
    test_rows=np.flatnonzero(namespace['split_df']['split'].to_numpy()=='test')
    namespace['LABELS'][test_rows]=np.random.default_rng(123).integers(0,2,size=namespace['LABELS'][test_rows].shape)
source=(ROOT/'pipeline.py').read_text()
chunks=source.split('# %% ')
verification=[]
for chunk in chunks:
    if not chunk.strip(): continue
    title=chunk.splitlines()[0]
    code='# '+chunk
    start=time.time()
    print('\nVERIFY',title,flush=True)
    try:
        exec(compile(code,title,'exec'),namespace)
        verification.append({'section':title,'status':'passed','seconds':round(time.time()-start,2)})
    except Exception:
        verification.append({'section':title,'status':'failed','traceback':traceback.format_exc()})
        (ROOT/('verification_no_leak_results.json' if os.environ.get('VERIFY_TEST_LABEL_INDEPENDENCE') else 'verification_results.json')).write_text(json.dumps(verification,indent=2))
        raise
    (ROOT/('verification_no_leak_results.json' if os.environ.get('VERIFY_TEST_LABEL_INDEPENDENCE') else 'verification_results.json')).write_text(json.dumps(verification,indent=2))
print('ALL SECTIONS VERIFIED',flush=True)

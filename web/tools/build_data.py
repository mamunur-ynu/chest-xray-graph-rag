import json, csv, base64, io
from PIL import Image
S='/home/claude/demo/src/'
cls=["Atelectasis","Cardiomegaly","Consolidation","Edema","Pleural Effusion"]
def rd(f): return list(csv.DictReader(open(S+f)))
met=rd('diagnosis_metrics.csv')
metrics=[{k:(float(v) if k in('AUC','F1','Precision','Recall') and v else v) for k,v in r.items() if k in('split','variant','class','AUC','F1','Precision','Recall')} for r in met]
ci=[{k:(float(v) if k not in('variant','metric','bootstrap_unit') else v) for k,v in r.items()} for r in rd('patient_bootstrap_ci.csv')]
ret=[{k:(float(v) if k!='variant' else v) for k,v in r.items()} for r in rd('retrieval_metrics.csv')]
fus=[{'variant':r['variant'],'alpha':float(r['alpha']),'auc':float(r['validation_macro_AUC'])} for r in rd('validation_fusion_search.csv')]
cur=[{'epoch':int(r['epoch']),'loss':float(r['train_BCE_plus_regularization']),'val':float(r['validation_macro_AUC'])} for r in rd('adapter_training.csv')]
base=rd('/../src/../src/'.replace('/../src/../src/','')+'') if False else None
bz=list(csv.reader(open('/mnt/user-data/uploads/02 🧠 DEEP LEARNING PRINCIPLES & PRACTICE [3 CREDITS]/output/cached-diagnostic/handover/baseline_zero_shot_auc.csv')))
cfg=json.load(open(S+'config.json'))
preds={r['image_index']:r for r in rd('test_predictions.csv')}
qc=json.load(open(S+'qualitative_cases.json'))
cases=[]
for q in qc:
    i=str(q['image_index']); r=preds[i]
    gt=json.loads(r['ground_truth_evaluation_only'])
    b=json.loads(r['MedCLIP (selected Part 1)_scores']); a=json.loads(r['MedCLIP + Adapter_scores'])
    bp=json.loads(r['MedCLIP (selected Part 1)_predictions']); ap=json.loads(r['Full agent workflow_predictions'])
    im=Image.open(S+f'case_{i}_baseline_attribution.png').convert('RGB'); im.thumbnail((620,520))
    buf=io.BytesIO(); im.save(buf,'JPEG',quality=78); 
    p=q['payload']
    cases.append(dict(id=int(i),gt=gt,base=b,adapter=a,basePred=bp,fullPred=ap,
      img='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode(),
      explanation=q['explanation'],knowledge=p['candidate_knowledge'],unresolved=p.get('unresolved_checks',[])))
kg=json.load(open(S+'chest_kg.json'))
kgs=dict(nodes=[{k:n.get(k) for k in('id','type','description','synonyms')} for n in kg['nodes']],
         edges=[{k:e.get(k) for k in('source','target','relation','weight','verified')} for e in kg['edges']])
D=dict(classes=cls,metrics=metrics,ci=ci,retrieval=ret,fusion=fus,curve=cur,
   baseline={'header':bz[0][1:],'rows':bz[1:]},config={k:cfg[k] for k in('seed','n_train','n_val','n_test','baseline_setting','adapter_epoch','graph_alpha','agent_beta','bootstrap_reps')},
   cases=cases,kg=kgs,leak=json.load(open('/mnt/user-data/uploads/02 🧠 DEEP LEARNING PRINCIPLES & PRACTICE [3 CREDITS]/output/fixed/heldout_independence_check.json')))
json.dump(D,open('/home/claude/demo/data.json','w'))
print(len(json.dumps(D))//1024,'KB', len(cases),'cases')

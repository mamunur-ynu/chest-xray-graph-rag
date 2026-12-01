import json, csv, base64, io
import numpy as np
from PIL import Image
from matplotlib import cm
S='/home/claude/demo/src/'
UP='/mnt/user-data/uploads/02 🧠 DEEP LEARNING PRINCIPLES & PRACTICE [3 CREDITS]/output/'
D=json.load(open('data.json'))                       # reuse metrics, ci, retrieval, fusion, curve, kg, leak
cls=D['classes']
cfg=json.load(open(S+'config.json'))
ids=[4301,4302,4297,4305,4309,4299,4298,4300,4303,4304]
targets=['Edema','Edema','Pleural Effusion','Consolidation','Consolidation','Consolidation','Pleural Effusion','Pleural Effusion','Consolidation','Consolidation']
jet=np.array([cm.jet(v/255)[:3] for v in range(256)])*255
def recover(path):
    im=np.array(Image.open(path).convert('RGB')).astype(float)
    o=im[169:477,38:347]; h=im[169:477,372:681]
    g=o.mean(2,keepdims=True).repeat(3,2)
    best=None
    for a in (0.36,0.38,0.40,0.42,0.44):
        cand=(1-a)*g[:,:,None,:]+a*jet[None,None,:,:]
        err=((cand-h[:,:,None,:])**2).sum(3)
        e=err.min(2).mean()
        if best is None or e<best[0]: best=(e,a,err.argmin(2))
    return best, Image.fromarray(o.astype('uint8'))
preds={r['image_index']:r for r in csv.DictReader(open(S+'test_predictions.csv'))}
for c,t in zip(D['cases'],targets):
    path=S+f"case_{c['id']}_baseline_attribution.png"
    (e,a,lvl),orig=recover(path)
    heat=Image.fromarray(lvl.astype('uint8')).resize((56,56),Image.BILINEAR)
    # keep only low-res heat (Grad-CAM is coarse anyway)
    arr=np.array(heat).astype('uint8')
    buf=io.BytesIO(); orig.save(buf,'JPEG',quality=86)
    c['img']='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
    c['heat']=base64.b64encode(arr.tobytes()).decode(); c['heatN']=56
    c['target']=t
    top=max(cls,key=lambda k:c['base'][k])
    print(c['id'],t,'argmax',top,'alpha',a,'err',round(e,1),'heat range',arr.min(),arr.max())
    c.pop('knowledge',None) if False else None
# all test scores
rows=list(csv.DictReader(open(S+'test_predictions.csv')))
test=dict(n=len(rows),gt=[[json.loads(r['ground_truth_evaluation_only'])[k] for k in cls] for r in rows],
  base=[[round(json.loads(r['MedCLIP (selected Part 1)_scores'])[k],5) for k in cls] for r in rows],
  adapter=[[round(json.loads(r['MedCLIP + Adapter_scores'])[k],5) for k in cls] for r in rows])
D['test']=test
D['thr']={'base':cfg['thresholds']['MedCLIP (selected Part 1)'],'adapter':cfg['thresholds']['MedCLIP + Adapter']}
json.dump(D,open('data2.json','w'))
print(len(json.dumps(D))//1024,'KB')

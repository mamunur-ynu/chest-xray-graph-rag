# Load a completed Part 1 export. It never downloads MedCLIP or trains the backbone.
import os, json, zipfile, shutil, hashlib, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
CACHE_INPUT = str(globals().get('CACHE_INPUT', os.environ.get('PART1_CACHE', ''))).strip()
CACHE_IMAGE_ROOT = str(globals().get('CACHE_IMAGE_ROOT', '')).strip()
input_root = Path('/kaggle/input')
def bounded_find(root, pattern, max_depth=6):
    import fnmatch
    found=[]
    folders=[Path(root)]
    for depth in range(max_depth+1):
        next_folders=[]
        for folder in folders:
            try:
                entries=list(os.scandir(folder))
            except OSError:
                continue
            for entry in entries:
                if entry.is_file() and fnmatch.fnmatch(entry.name,pattern): found.append(Path(entry.path))
                elif entry.is_dir() and len(entries)<4096: next_folders.append(Path(entry.path))
        folders=next_folders
    return sorted(found)
if not CACHE_INPUT:
    local = Path('/Users/mim/Downloads/mamunur_part1_handover (1).zip')
    if local.is_file():
        CACHE_INPUT = str(local)
    elif input_root.exists():
        candidates = bounded_find(input_root,'image_embeddings.npz')
        complete = [p.parent for p in candidates if (p.parent/'config.json').is_file() and (p.parent/'sample_outputs_10.json').is_file()]
        # Prefer the export containing reports (the updated frozen/CLAHE Part 1).
        complete.sort(key=lambda p: ((p/'report_embeddings.npz').exists(),str(p)), reverse=True)
        if complete:
            CACHE_INPUT = str(complete[0])
        else:
            archives = bounded_find(input_root,'*handover*.zip')
            if archives: CACHE_INPUT = str(max(archives,key=lambda p:p.stat().st_size))
if not CACHE_INPUT:
    raise FileNotFoundError('Attach the completed mamunur_part1_handover ZIP as a Kaggle input, or set CACHE_INPUT to its local path. This cached notebook does not rerun Part 1.')
source = Path(CACHE_INPUT).expanduser()
working = Path('/kaggle/working') if Path('/kaggle').exists() else Path(globals().get('LOCAL_WORK_DIR', Path.cwd()/'cached_work'))
working.mkdir(parents=True,exist_ok=True)
OUT_DIR = str(working/'handover')
Path(OUT_DIR).mkdir(parents=True,exist_ok=True)
if source.is_file() and zipfile.is_zipfile(source):
    cache_root = working/'part1_cache_extracted'
    cache_root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(source) as z:
        for member in z.infolist():
            destination = (cache_root/member.filename).resolve()
            if not destination.is_relative_to(cache_root.resolve()):
                raise ValueError('Unsafe path in cache archive')
        z.extractall(cache_root)
    roots = [p.parent for p in cache_root.rglob('image_embeddings.npz')]
    if len(roots)!=1: raise ValueError('Cache ZIP must contain exactly one Part 1 export.')
    cache_root=roots[0]
else:
    cache_root=source
required_files=['config.json','splits.csv','image_embeddings.npz','class_text_embeddings.npy','kg_node_index.json','kg_node_medclip_text.npy','kg_node2vec.npy','chest_kg.json','sample_outputs_10.json']
for filename in required_files:
    if not (cache_root/filename).is_file(): raise FileNotFoundError(f'Missing Part 1 cache file: {filename}')
config=json.loads((cache_root/'config.json').read_text())
a=np.load(cache_root/'image_embeddings.npz',allow_pickle=True)
split_df=pd.read_csv(cache_root/'splits.csv')
assert np.array_equal(split_df['Path'].astype(str).to_numpy(),a['paths'].astype(str)), 'Image/cache row alignment mismatch.'
assert np.array_equal(split_df['split'].astype(str).to_numpy(),a['split'].astype(str)), 'Split/cache row alignment mismatch.'
CLASS_NAMES=list(map(str,a['class_names']))
LABELS=np.asarray(a['labels'],dtype=np.int64)
np.testing.assert_array_equal(split_df[CLASS_NAMES].to_numpy(),LABELS)
IMG_EMB=np.asarray(a['embeddings'],dtype=np.float32)
CLASS_EMB=np.load(cache_root/'class_text_embeddings.npy')
SCORE_METHOD=str(a['score_method'].item())
USE_CLAHE=bool(a['use_clahe'].item())
assert SCORE_METHOD == config['score_method'] and USE_CLAHE == bool(config['use_clahe'])
ZS_SCORES=np.asarray(a['zero_shot_scores'],dtype=np.float32)
ALL_SCORES={}
for method in ('raw','softmax5','vs_normal'):
    for suffix,display_suffix in (('',''),('_CLAHE',' + CLAHE')):
        key='scores_'+method+suffix
        if key in a: ALL_SCORES[method+display_suffix]=a[key]
NODE_LIST=[x['node'] for x in json.loads((cache_root/'kg_node_index.json').read_text())]
NODE_TXT_EMB=np.load(cache_root/'kg_node_medclip_text.npy')
N2V_EMB=np.load(cache_root/'kg_node2vec.npy')
try:
    KG=nx.node_link_graph(json.loads((cache_root/'chest_kg.json').read_text()),edges='edges')
except TypeError:
    KG=nx.node_link_graph(json.loads((cache_root/'chest_kg.json').read_text()),link='edges')
# Resolve image paths from the existing attached CheXpert input, when present.
image_bases=[]
if CACHE_IMAGE_ROOT: image_bases.append(Path(CACHE_IMAGE_ROOT))
if input_root.exists():
    for valid_csv in bounded_find(input_root,'valid.csv'):
        image_bases.extend([valid_csv.parent,valid_csv.parent.parent])
old_to_new={}
for row in split_df[['Path','abs_path']].itertuples(index=False):
    old=row.abs_path
    new=old
    if not Path(old).is_file():
        relative=str(row.Path)
        without_prefix=relative.split('/',1)[1] if '/' in relative else relative
        found=next((base/rel for base in image_bases for rel in (relative,without_prefix) if (base/rel).is_file()),None)
        if found is not None: new=str(found)
    old_to_new[old]=new
split_df['abs_path']=split_df['abs_path'].map(old_to_new)
HEATMAP_DIR=str(Path(OUT_DIR)/'heatmaps')
Path(HEATMAP_DIR).mkdir(exist_ok=True)
for file in (cache_root/'heatmaps').glob('*'):
    dest=Path(HEATMAP_DIR)/file.name
    if file.resolve()!=dest.resolve(): shutil.copy2(file,dest)
samples=json.loads((cache_root/'sample_outputs_10.json').read_text())
for sample in samples:
    sample['image_path']=old_to_new.get(sample['image_path'],sample['image_path'])
    for key in ('heatmap_png','heatmap_npy'):
        if sample.get(key): sample[key]=str(Path(HEATMAP_DIR)/Path(sample[key]).name)
(Path(OUT_DIR)/'sample_outputs_10.json').write_text(json.dumps(samples,indent=2))
for file in ['config.json','baseline_zero_shot_auc.csv','image_report_retrieval.csv','report_link_check.csv']:
    if (cache_root/file).is_file() and (cache_root/file).resolve()!=(Path(OUT_DIR)/file).resolve(): shutil.copy2(cache_root/file,Path(OUT_DIR)/file)
# Standard MedCLIP image preprocessing, used only if actual X-rays are present.
def load_xray(path,use_clahe=False):
    from PIL import Image
    import torch
    image=Image.open(path).convert('L')
    if use_clahe:
        import cv2
        image=Image.fromarray(cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(np.array(image)))
    side=max(image.size)
    canvas=Image.new('L',(side,side),0)
    canvas.paste(image,((side-image.width)//2,(side-image.height)//2))
    canvas=canvas.resize((224,224),Image.Resampling.BICUBIC).convert('RGB')
    array=(np.asarray(canvas,dtype=np.float32)/255.-float(config['img_mean']))/float(config['img_std'])
    return torch.from_numpy(array).permute(2,0,1).unsqueeze(0).contiguous(),canvas
print('Loaded completed Part 1 cache:',cache_root)
print('Selected:',SCORE_METHOD,'| CLAHE:',USE_CLAHE,'| images:',len(split_df),'| baseline SHA256:',hashlib.sha256(ZS_SCORES.tobytes()).hexdigest())
print('Original X-rays available:',sum(Path(p).is_file() for p in split_df['abs_path']))

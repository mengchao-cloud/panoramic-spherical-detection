import os
from pathlib import Path
import json,hashlib,math
import torch
ROOT=Path(os.environ["PAGER_RUN_ROOT"])
DATA=Path(os.environ.get('PAGER_DATA_ROOT', ROOT/'data'))/'annotations'
IMAGES=Path(os.environ.get('PAGER_DATA_ROOT', ROOT/'data'))/'images'
RECORD_ROOT=ROOT/'progress_records'
SHAPE=(1024,2048)
def write(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));tmp.replace(path)
def collate(items):return torch.stack([x for x,t in items]),[t for x,t in items]
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def tensor_sha(module):
 h=hashlib.sha256()
 for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def radians(b):return [(b[0]-180)*math.pi/180,(90-b[1])*math.pi/180,b[2]*math.pi/180,b[3]*math.pi/180,0.]
def ground_truth(dataset):
 return dict(images=dataset.images,categories=dataset.categories,annotations=[dict(a,bbox=radians(a['bbox'])) for im in dataset.images for a in dataset.annotations[im['id']]])

from pathlib import Path
import time,math
import torch
from torch.utils.data import DataLoader
from .common import *
from .data import Indoor360

@torch.no_grad()
def evaluate(backbone,model,folder,batch=4,split='val',progress=None):
 annotation=DATA/('val_full.json' if split=='val' else 'train_full.json');images=IMAGES/('val2017' if split=='val' else 'train2017')
 dataset=Indoor360(annotation,images,SHAPE,inference_only=True);loader=DataLoader(dataset,batch_size=batch,num_workers=0,pin_memory=True,collate_fn=collate)
 model.eval();rows=[];ids=[];forward_seconds=0.0
 for x,targets in loader:
  torch.cuda.synchronize()
  start=time.perf_counter()
  output=model.predict(model(backbone(x.cuda(non_blocking=True))))
  torch.cuda.synchronize()
  forward_seconds+=time.perf_counter()-start
  for t,p in zip(targets,output):
   iid=int(t['image_id']);ids.append(iid)
   for b,s,l in zip(p['bfov'].cpu().tolist(),p['scores'].cpu().tolist(),p['labels'].cpu().tolist()):
    assert all(math.isfinite(v) for v in b) and math.isfinite(s)
    rows.append(dict(image_id=iid,category_id=dataset.cat_ids[l],bbox=radians(b),score=s,area=max(1e-10,b[2]*b[3]*(math.pi/180)**2),iscrowd=0))
  if len(ids)%100<batch:
   print('EVAL',split,len(ids),len(dataset),flush=True)
   if progress:progress(len(ids),len(dataset))
 assert len(ids)==len(set(ids))==len(dataset)
 rows.sort(key=lambda r:(r['image_id'],-r['score']))
 for i,r in enumerate(rows):r['id']=i+1
 gt=ground_truth(Indoor360(annotation,images,SHAPE));pd=dict(images=dataset.images,categories=dataset.categories,annotations=rows)
 folder=Path(folder);write(folder/'gt.json',gt);write(folder/'predictions.json',pd);write(folder/'image_ids.json',sorted(ids))
 from .scoring import score
 metric=score(gt,pd);metric.update(inference_seconds=forward_seconds,optimization_steps=0,prediction_sha256=sha(folder/'predictions.json'));write(folder/'metrics.json',metric)
 return metric

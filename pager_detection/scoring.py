import json,time,numpy as np,torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .geometry import projected_pairs
from .ops import box_iou_rotated
device='cuda' if torch.cuda.is_available() else 'cpu'
def aligned(a,b):
 a=torch.as_tensor(a[:,:4],dtype=torch.float32,device=device);b=torch.as_tensor(b[:,:4],dtype=torch.float32,device=device)
 x,y=projected_pairs(a,b)
 return box_iou_rotated(x,y,'iou',aligned=True).clamp(0,1).cpu().numpy()
def deg(b):
 b=np.rad2deg(np.array(b,dtype=np.float32).reshape(-1,5));b[:,0]+=180;b[:,1]=90-b[:,1];return b
def score(gt,pd):
 gs={};ds={}
 for a in gt['annotations']:gs.setdefault((a['image_id'],a['category_id']),[]).append(a)
 for a in pd['annotations']:ds.setdefault((a['image_id'],a['category_id']),[]).append(a)
 cache={};pairs_a=[];pairs_b=[];layout=[];offset=0
 for key in sorted(set(gs)|set(ds)):
  d=sorted(ds.get(key,[]),key=lambda a:-a['score'])[:100];ds[key]=d;g=gs.get(key,[])
  if not d or not g:cache[key]=np.zeros((len(d),len(g)));continue
  a=deg([x['bbox'] for x in d]);b=deg([x['bbox'] for x in g]);n=len(a)*len(b)
  pairs_a.append(np.repeat(a,len(b),axis=0));pairs_b.append(np.tile(b,(len(a),1)));layout.append((key,offset,n,len(a),len(b)));offset+=n
 a=np.concatenate(pairs_a) if pairs_a else np.empty((0,5));b=np.concatenate(pairs_b) if pairs_b else np.empty((0,5));start=time.perf_counter()
 values=np.concatenate([aligned(a[k:k+65536],b[k:k+65536]) for k in range(0,len(a),65536)]) if len(a) else np.empty(0)
 seconds=time.perf_counter()-start
 assert np.isfinite(values).all()
 for key,start_,n,m,k in layout:cache[key]=values[start_:start_+n].reshape(m,k)
 print('IOU_PAIRS',len(values),'DEVICE',device,'SECONDS',seconds,flush=True)
 cg=COCO();cg.dataset=gt;cg.createIndex();cd=COCO();cd.dataset=pd;cd.createIndex()
 class Eval(COCOeval):
  def computeIoU(self,imgId,catId):return cache.get((imgId,catId),[])
 ev=Eval(cg,cd,'bbox');ev.params.maxDets=[1,10,100];ev.evaluate();ev.accumulate();ev.summarize()
 tp=fp=fn=0;best=0.;ng=0
 for entry in ev.evalImgs:
  if entry is None or list(entry['aRng'])!=list(ev.params.areaRng[0]):continue
  qualified=np.asarray(entry['dtScores'])>=.3
  ignored=np.asarray(entry['dtIgnore'][0],dtype=bool)
  matched=np.asarray(entry['dtMatches'][0])>0
  tp+=int((qualified & ~ignored & matched).sum())
  fp+=int((qualified & ~ignored & ~matched).sum())
  gtids=np.asarray(entry['gtIds']); gi=np.asarray(entry['gtIgnore'],dtype=bool)
  matched_ids=set(np.asarray(entry['dtMatches'][0])[qualified & ~ignored & matched].tolist())
  fn+=sum(int(not ignore and gid not in matched_ids) for gid,ignore in zip(gtids,gi))
 tops={}
 for iid in [im['id'] for im in gt['images']]:
  candidates=[a for a in pd['annotations'] if a['image_id']==iid and a['score']>=.3]
  tops[iid]={a['id'] for a in sorted(candidates,key=lambda x:-x['score'])[:100]}
 for key,ious in cache.items():
  d=ds.get(key,[]);g=gs.get(key,[])
  valid=[j for j,x in enumerate(g) if not x.get('ignore',False) and not x.get('iscrowd',False)];ng+=len(valid)
  qualified=[i for i,x in enumerate(d) if x['id'] in tops.get(key[0],set())]
  if qualified and valid:best+=float(ious[np.ix_(qualified,valid)].max(axis=0).sum())
 assert tp>=0 and fp>=0 and fn>=0
 precision=tp/(tp+fp) if tp+fp else 0;recall=tp/(tp+fn) if tp+fn else 0
 row=dict(images=len(gt['images']),classes=len(gt['categories']),TP=tp,FP=fp,FN=fn,Precision=precision,Recall=recall,F1=2*precision*recall/(precision+recall) if precision+recall else 0,AP=float(ev.stats[0]),AP50=float(ev.stats[1]),AP75=float(ev.stats[2]),mean_best_IoU=best/ng if ng else None,definition="COCO AP; fuchenyue Sph2Pob arc/equator; counts score>=.3 IoU>=.5; mean_best global top100; crowd ignored",backend=device)
 return row

"""Detector adapters. Source lineage and scope are recorded in ports_manifest.json."""
import sys,math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor/detr_reference'))
from .geometry import to_degrees,pairwise_iou
from .backbone import PaGeRFeatureAdapter
from .vendor.spherical import SphereImageUtils as Sphere
from .periodic_coder import bbox2delta,delta2bbox

@torch.no_grad()
def spherical_nms(boxes,scores,labels,threshold=.5,limit=100):
 order=scores.argsort(descending=True);kept=[]
 while len(order) and len(kept)<limit:
  i=order[0];kept.append(i);other=order[1:]
  if not len(other):break
  same=labels[other]==labels[i];reject=torch.zeros_like(same)
  if same.any():reject[same]=pairwise_iou(boxes[i:i+1],boxes[other[same]])[0]>threshold
  order=other[~reject]
 return torch.stack(kept) if kept else torch.empty(0,dtype=torch.long,device=boxes.device)

class DETRHead(nn.Module):
 def __init__(self):
  super().__init__()
  from .ops import enable_native_attention
  enable_native_attention()
  from .detr_config import arguments
  from .detr_model import PanoramaDETR,SphericalMatcher,SphericalCriterion,BFoVPostProcess
  from models.deformable_transformer import build_deforamble_transformer
  from models.position_encoding import PositionEmbeddingSine
  a=arguments();stub=nn.Module();stub.strides=[16,32,64,128];stub.num_channels=[256]*4
  self.detector=PanoramaDETR(stub,build_deforamble_transformer(a),37,300,4,aux_loss=True,with_box_refine=False,two_stage=False)
  self.position=PositionEmbeddingSine(128,normalize=True)
  self.weights={'loss_ce':2.,'loss_bfov':5.,'loss_sph_iou':2.}
  self.weights.update({k+'_'+str(i):v for i in range(5) for k,v in list(self.weights.items())})
  self.criterion=SphericalCriterion(37,SphericalMatcher(),self.weights,['labels','boxes','cardinality'],.25)
  self.post=BFoVPostProcess()
 def forward(self,maps):
  from util.misc import NestedTensor,inverse_sigmoid
  d=self.detector;srcs=[];masks=[];pos=[]
  for x,projection in zip(maps,d.input_proj):
   m=torch.zeros((len(x),*x.shape[-2:]),device=x.device,dtype=torch.bool)
   srcs.append(projection(x));masks.append(m);pos.append(self.position(NestedTensor(x,m)))
  hs,initial,inter,_,_=d.transformer(srcs,masks,pos,d.query_embed.weight)
  outputs=[]
  for i,h in enumerate(hs):
   ref=inverse_sigmoid(initial if i==0 else inter[i-1]);b=d.bbox_embed[i](h)
   b=torch.cat([b[...,:2]+ref,b[...,2:]],-1)
   outputs.append(dict(pred_logits=d.class_embed[i](h),pred_bfov=b.sigmoid()))
  return dict(outputs[-1],aux_outputs=outputs[:-1])
 def losses(self,out,targets):return self.criterion(out,targets)
 def predict(self,out):return self.post(out)

class CenterHead(nn.Module):
 def __init__(self):
  super().__init__();self.weights={'loss_center_heatmap':1.,'loss_wh':10.,'loss_offset':1.}
  self.neck=nn.Sequential(nn.Conv2d(256,256,3,padding=1),nn.GroupNorm(32,256),nn.ReLU())
  def branch(c):return nn.Sequential(nn.Conv2d(256,64,3,padding=1),nn.ReLU(),nn.Conv2d(64,c,1))
  self.heatmap=branch(37);self.wh=branch(2);self.offset=branch(2)
  nn.init.constant_(self.heatmap[-1].bias,-math.log(9))
  for head in [self.wh,self.offset]:
   for m in head.modules():
    if isinstance(m,nn.Conv2d):nn.init.normal_(m.weight,std=.001);nn.init.zeros_(m.bias)
 def forward(self,maps):
  x=self.neck(sum(F.interpolate(x,size=(128,256),mode='bilinear',align_corners=False) for x in maps)/len(maps))
  return self.heatmap(x).sigmoid(),self.wh(x),self.offset(x)
 def targets(self,out,targets):
  heat,wh,off=out;ht=torch.zeros_like(heat);wt=torch.zeros_like(wh);ot=torch.zeros_like(off);mask=torch.zeros_like(wh,dtype=torch.bool);n=0;h,w=heat.shape[-2:]
  for i,t in enumerate(targets):
   deg=to_degrees(t['bfov']);boxes=torch.cat([torch.stack([torch.deg2rad(deg[:,0]-180),torch.deg2rad(90-deg[:,1]),torch.deg2rad(deg[:,2]),torch.deg2rad(deg[:,3])],-1),deg.new_zeros((len(deg),1))],-1)
   for b,c in zip(boxes,t['labels']):
    Sphere.gen_gaussian_target(ht[i,c],b[None],threshold=.3,auto_ajust=False)
    xy=Sphere.theta_phi2pxpy(b[:2],w,h,clamp=False);ix,iy=xy.long();wt[i,:,iy,ix]=b[2:4];ot[i,:,iy,ix]=xy-xy.long();mask[i,:,iy,ix]=True;n+=1
  return ht,wt,ot,mask,max(n,1)
 def losses(self,out,targets):
  heat,wh,off=out;ht,wt,ot,mask,n=self.targets(out,targets);p=heat.clamp(1e-6,1-1e-6);positive=ht.eq(1)
  loss_heat=(-(p.log())*(1-p).square()*positive-(1-p).log()*p.square()*(1-ht).pow(4)*~positive).sum()/n
  return dict(loss_center_heatmap=loss_heat,loss_wh=(wh[mask]-wt[mask]).abs().sum()/(2*n),loss_offset=(off[mask]-ot[mask]).abs().sum()/(2*n))
 @torch.no_grad()
 def predict(self,out):
  heat,wh,offset=out;heat=heat*(F.max_pool2d(heat,3,1,1)==heat);h,w=heat.shape[-2:];results=[]
  for p,b,o in zip(heat,wh,offset):
   scores,ids=p.flatten().topk(100);labels=ids//(h*w);idx=ids%(h*w);xy=torch.stack([(idx%w).float(),(idx//w).float()])+o.reshape(2,-1)[:,idx]
   lonlat=Sphere.pxpy2theta_phi(xy,w,h);sizes=torch.rad2deg(b.reshape(2,-1)[:,idx]).T
   boxes=torch.cat([torch.stack([torch.remainder(torch.rad2deg(lonlat[0])+180,360),(90-torch.rad2deg(lonlat[1])).clamp(1e-4,179.9999)],-1),sizes],-1)
   valid=torch.isfinite(boxes).all(-1)&(sizes>0).all(-1)&(sizes<180).all(-1)
   boxes=boxes[valid];scores=scores[valid];labels=labels[valid]
   keep=spherical_nms(boxes,scores,labels)
   results.append(dict(bfov=boxes[keep],scores=scores[keep],labels=labels[keep]))
  return results

class RetinaHead(nn.Module):
 def __init__(self):
  super().__init__();self.weights={'loss_focal':1.,'loss_bbox':1.}
  self.extra=nn.Conv2d(256,256,3,stride=2,padding=1)
  def tower():return nn.Sequential(*[m for _ in range(4) for m in [nn.Conv2d(256,256,3,padding=1),nn.ReLU()]])
  self.cls_tower=tower();self.reg_tower=tower();self.cls=nn.Conv2d(256,9*37,3,padding=1);self.reg=nn.Conv2d(256,9*4,3,padding=1)
  for m in self.modules():
   if isinstance(m,nn.Conv2d):nn.init.normal_(m.weight,std=.01);nn.init.zeros_(m.bias)
  nn.init.constant_(self.cls.bias,-math.log(99));self._anchors={}
 def anchors(self,h,w,device):
  key=(h,w,str(device))
  if key not in self._anchors:
   ratios=torch.tensor([.5,1.,2.],device=device);scales=4*2**(torch.arange(3,device=device)/3)
   ws=(1/ratios.sqrt())[:,None]*scales[None];hs=ratios.sqrt()[:,None]*scales[None]
   yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
   center=torch.stack([xx*360/(w-1),yy*180/(h-1)],-1).reshape(-1,1,2).expand(-1,9,-1)
   size=torch.stack([ws.flatten()*360/(w-1),hs.flatten()*180/(h-1)],-1)[None].expand(h*w,-1,-1)
   self._anchors[key]=torch.cat([center,size],-1).reshape(-1,4)
  return self._anchors[key]
 def forward(self,maps):
  pyramid=list(maps)+[self.extra(F.relu(maps[-1]))];outputs=[]
  for x in pyramid:
   b,_,h,w=x.shape
   c=self.cls(self.cls_tower(x)).permute(0,2,3,1).reshape(b,-1,37)
   r=self.reg(self.reg_tower(x)).permute(0,2,3,1).reshape(b,-1,4)
   anchors=self.anchors(h,w,x.device)
   # BFoV projection is defined for FoV<180. Drop invalid anchors together
   # with corresponding logits/deltas before assignment, regression and NMS.
   valid=torch.isfinite(anchors).all(-1)&(anchors[:,2:]>0).all(-1)&(anchors[:,2:]<180).all(-1)
   outputs.append((c[:,valid],r[:,valid],anchors[valid]))
  return outputs
 def losses(self,out,targets):
  logits=torch.cat([x[0] for x in out],1);deltas=torch.cat([x[1] for x in out],1);anchors=torch.cat([x[2] for x in out]);lc=logits.sum()*0;lb=deltas.sum()*0;total=0
  for c,d,t in zip(logits,deltas,targets):
   gt=to_degrees(t['bfov']);labels=t['labels'];target=torch.zeros_like(c)
   if len(gt):
    with torch.no_grad():
     iou=pairwise_iou(anchors,gt);best,assigned=iou.max(1);positive=best>=.5;valid=(best<.4)|positive
     gt_best=iou.max(0).values
     for j in range(len(gt)):
      if gt_best[j]>=0:
       low_quality=iou[:,j]==gt_best[j];positive[low_quality]=True;valid[low_quality]=True;assigned[low_quality]=j
    target[positive,labels[assigned[positive]]]=1
    lb=lb+(d[positive]-bbox2delta(anchors[positive],gt[assigned[positive]])).abs().sum()
    total+=max(int(positive.sum()),1)
   else:positive=torch.zeros(len(c),device=c.device,dtype=torch.bool);valid=~positive;total+=1
   lc=lc+sigmoid_focal_loss(c[valid],target[valid],alpha=.25,gamma=2.,reduction='sum')
  return dict(loss_focal=lc/max(total,1),loss_bbox=lb/max(total,1))
 @torch.no_grad()
 def predict(self,out):
  results=[]
  for batch in range(len(out[0][0])):
   boxes=[];scores=[];labels=[]
   for cls,delta,anchors in out:
    prob=cls[batch].sigmoid();where=(prob>.05).nonzero()
    if not len(where):continue
    s=prob[where[:,0],where[:,1]];keep=s.argsort(descending=True)[:1000];where=where[keep];s=s[keep]
    boxes.append(delta2bbox(anchors[where[:,0]],delta[batch,where[:,0]]));scores.append(s);labels.append(where[:,1])
   if boxes:b=torch.cat(boxes);s=torch.cat(scores);l=torch.cat(labels);k=spherical_nms(b,s,l);b,s,l=b[k],s[k],l[k]
   else:b=out[0][0].new_empty((0,4));s=b.new_empty(0);l=torch.empty(0,dtype=torch.long,device=b.device)
   results.append(dict(bfov=b,scores=s,labels=l))
  return results

class Detector(nn.Module):
 def __init__(self,name):
  super().__init__()
  # Every group starts from the exact same adapter tensors, independent of head RNG.
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(20261112);self.adapter=PaGeRFeatureAdapter()
  from .classic_heads import DenseHead,RCNNHead
  if name=='retinanet':self.head=RetinaHead()
  elif name=='detr':self.head=DETRHead()
  elif name in ('fcos','atss'):self.head=DenseHead(name)
  elif name in ('faster_rcnn','cascade_rcnn'):self.head=RCNNHead(cascade=name=='cascade_rcnn')
  else:raise ValueError(name)
  self.weights=self.head.weights
 def forward(self,features):return self.head(self.adapter(features))
 def losses(self,out,targets):return self.head.losses(out,targets)
 def predict(self,out):return self.head.predict(out)

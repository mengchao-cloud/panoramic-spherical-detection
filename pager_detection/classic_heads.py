"""Classic planar detector structures with explicitly documented BFoV geometry.

FCOS: angular-proxy distances following sphdet DistancePointSphBBoxCoder.
ATSS: level-wise nearest candidates, IoU mean+std, center-inside constraint.
RCNN: spherical RPN, tangent-plane RoI resampling, class-specific refinement.
No planar IoU or planar RoIAlign is used.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss
from .geometry import to_degrees, pairwise_iou, differentiable_iou
from .heads import RetinaHead, spherical_nms
from .periodic_coder import bbox2delta, delta2bbox
from .seam import EndpointPeriodicConv


def wrap(x):
    return (x + 180).remainder(360) - 180


def tower():
    return nn.Sequential(*[v for _ in range(4) for v in
        (EndpointPeriodicConv(256,256,3,padding=1), nn.GroupNorm(32,256), nn.ReLU())])


def initialize(module):
    for m in module.modules():
        if isinstance(m,nn.Conv2d):
            nn.init.normal_(m.weight,std=.01)
            if m.bias is not None: nn.init.zeros_(m.bias)


def points_for(x):
    h,w=x.shape[-2:]
    y,xg=torch.meshgrid(torch.linspace(0,180,h,device=x.device),
                        torch.linspace(0,360,w,device=x.device),indexing='ij')
    p=torch.stack([xg,y],-1).reshape(-1,2)
    return p,p.new_tensor([360/(w-1),180/(h-1)])


def inside(points,boxes):
    dx=wrap(points[:,None,0]-boxes[None,:,0]);dy=points[:,None,1]-boxes[None,:,1]
    return (dx.abs()<boxes[None,:,2]/2)&(dy.abs()<boxes[None,:,3]/2)


def distances(points,boxes):
    dx=wrap(points[:,0]-boxes[:,0]);dy=points[:,1]-boxes[:,1]
    return torch.stack([boxes[:,2]/2+dx,boxes[:,3]/2+dy,
                        boxes[:,2]/2-dx,boxes[:,3]/2-dy],-1)


def decode_distance(p,d):
    return torch.stack([(p[:,0]+(d[:,2]-d[:,0])/2).remainder(360),
        (p[:,1]+(d[:,3]-d[:,1])/2).clamp(1e-4,179.9999),
        (d[:,0]+d[:,2]).clamp(1e-4,179.9),
        (d[:,1]+d[:,3]).clamp(1e-4,179.9)],-1)


class DenseHead(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.cls_tower=tower();self.reg_tower=tower()
        self.cls=EndpointPeriodicConv(256,37,3,padding=1)
        self.reg=EndpointPeriodicConv(256,4,3,padding=1)
        self.center=EndpointPeriodicConv(256,1,3,padding=1)
        self.extra=nn.Conv2d(256,256,3,stride=2,padding=1)
        self.scales=nn.Parameter(torch.ones(5))
        self.weights={'loss_cls':1.,'loss_bbox':1. if kind=='fcos' else 2.,'loss_centerness':1.}
        initialize(self);nn.init.constant_(self.cls.bias,-math.log(99))

    def forward(self,maps):
        out=[]
        for level,x in enumerate(list(maps)+[self.extra(F.relu(maps[-1]))]):
            p,spacing=points_for(x);regfeat=self.reg_tower(x);b=len(x)
            cls=self.cls(self.cls_tower(x)).permute(0,2,3,1).reshape(b,-1,37)
            r=self.reg(regfeat).permute(0,2,3,1).reshape(b,-1,4)*self.scales[level]
            c=self.center(regfeat).permute(0,2,3,1).reshape(b,-1)
            if self.kind=='fcos':
                r=r.clamp(-8,8).exp()*spacing.repeat(2)
                anchors=None
            else:
                # ATSS's one square anchor per position, scale 8.
                size=spacing*8
                anchors=torch.cat([p,size[None].expand(len(p),-1)],-1)
            valid=(p[:,1]>0)&(p[:,1]<180)&(p[:,0]<360)
            if anchors is not None:valid&=(anchors[:,2:]<180).all(-1)
            out.append((cls[:,valid],r[:,valid],c[:,valid],p[valid],spacing,
                        anchors[valid] if anchors is not None else None))
        return out

    @torch.no_grad()
    def assign(self,out,gt):
        p=torch.cat([o[3] for o in out]);n=len(p)
        matched=torch.zeros(n,dtype=torch.long,device=p.device)
        positive=torch.zeros(n,dtype=torch.bool,device=p.device)
        if not len(gt):return matched,positive
        valid_inside=inside(p,gt)
        if self.kind=='fcos':
            # Distances are measured in each level's ERP feature pixels;
            # FCOS ranges use input pixels, with SHAPE=1024x2048.
            dx=wrap(p[:,None,0]-gt[None,:,0]);dy=p[:,None,1]-gt[None,:,1]
            ds=torch.stack([gt[None,:,2]/2+dx,gt[None,:,3]/2+dy,
                            gt[None,:,2]/2-dx,gt[None,:,3]/2-dy],-1)
            pixel=ds*ds.new_tensor([2048/360,1024/180]*2)
            allowed=[]
            ranges=[(-1,128),(128,256),(256,512),(512,1024),(1024,float('inf'))]
            start=0
            for o,(lo,hi) in zip(out,ranges):
                end=start+len(o[3]);mx=pixel[start:end].max(-1).values
                near=(dx[start:end].abs()<o[4][0]*1.5)&(dy[start:end].abs()<o[4][1]*1.5)
                allowed.append((mx>=lo)&(mx<=hi)&near);start=end
            ok=valid_inside&torch.cat(allowed)
            area=(gt[:,2]*gt[:,3])[None].expand(n,-1).clone();area[~ok]=float('inf')
            best,matched=area.min(1);positive=torch.isfinite(best)
        else:
            anchors=torch.cat([o[5] for o in out]);iou=pairwise_iou(anchors,gt)
            # Angular great-circle distance, invariant at ERP seam.
            lon=torch.deg2rad(p[:,0]);lat=torch.deg2rad(90-p[:,1])
            glon=torch.deg2rad(gt[:,0]);glat=torch.deg2rad(90-gt[:,1])
            cos=lat[:,None].sin()*glat[None].sin()+lat[:,None].cos()*glat[None].cos()*(lon[:,None]-glon[None]).cos()
            candidates=[];offset=0
            for o in out:
                count=len(o[3])
                if count:candidates.append((-cos[offset:offset+count]).topk(min(9,count),dim=0,largest=False).indices+offset)
                offset+=count
            ids=torch.cat(candidates);g=torch.arange(len(gt),device=p.device)[None].expand_as(ids)
            vals=iou[ids,g];threshold=vals.mean(0)+vals.std(0,unbiased=True)
            ok=torch.zeros_like(iou,dtype=torch.bool);ok[ids,g]=vals>=threshold
            ok&=valid_inside
            quality=iou.masked_fill(~ok,-1);best,matched=quality.max(1);positive=best>=0
        return matched,positive

    def losses(self,out,targets):
        cls=torch.cat([o[0] for o in out],1);reg=torch.cat([o[1] for o in out],1)
        ctr=torch.cat([o[2] for o in out],1);p=torch.cat([o[3] for o in out])
        anchors=torch.cat([o[5] for o in out]) if self.kind=='atss' else None
        lc=cls.sum()*0;lb=reg.sum()*0;ln=ctr.sum()*0;num=0;den=0.
        for c,r,z,t in zip(cls,reg,ctr,targets):
            gt=to_degrees(t['bfov']);matched,pos=self.assign(out,gt);target=torch.zeros_like(c)
            num+=max(int(pos.sum()),1)
            if pos.any():
                g=gt[matched[pos]];target[pos,t['labels'][matched[pos]]]=1
                d=distances(p[pos],g).clamp_min(1e-6)
                quality=((d[:,[0,2]].min(1).values/d[:,[0,2]].max(1).values)*
                         (d[:,[1,3]].min(1).values/d[:,[1,3]].max(1).values)).sqrt()
                pred=decode_distance(p[pos],r[pos]) if self.kind=='fcos' else delta2bbox(anchors[pos],r[pos])
                iou=differentiable_iou(pred,g).clamp_min(1e-6)
                value=-iou.log() if self.kind=='fcos' else 1-iou
                lb=lb+(value*quality).sum();den+=float(quality.sum())
                ln=ln+F.binary_cross_entropy_with_logits(z[pos],quality,reduction='sum')
            lc=lc+sigmoid_focal_loss(c,target,alpha=.25,gamma=2,reduction='sum')
        return dict(loss_cls=lc/max(num,1),loss_bbox=lb/max(den,1e-6),loss_centerness=ln/max(num,1))

    @torch.no_grad()
    def predict(self,out):
        results=[]
        for batch in range(len(out[0][0])):
            boxes=[];scores=[];labels=[]
            for c,r,z,p,spacing,a in out:
                prob=(c[batch].sigmoid()*z[batch].sigmoid()[:,None]).sqrt()
                ids=(prob>.05).nonzero();s=prob[ids[:,0],ids[:,1]]
                order=s.argsort(descending=True)[:1000];ids=ids[order];s=s[order]
                b=decode_distance(p[ids[:,0]],r[batch,ids[:,0]]) if self.kind=='fcos' else delta2bbox(a[ids[:,0]],r[batch,ids[:,0]])
                boxes.append(b);scores.append(s);labels.append(ids[:,1])
            b=torch.cat(boxes);s=torch.cat(scores);l=torch.cat(labels);k=spherical_nms(b,s,l)
            results.append(dict(bfov=b[k],scores=s[k],labels=l[k]))
        return results


def sample_indices(labels,batch_size,positive_fraction):
    pos=(labels>0).nonzero().flatten();neg=(labels==0).nonzero().flatten()
    pos=pos[torch.randperm(len(pos),device=pos.device)[:int(batch_size*positive_fraction)]]
    neg=neg[torch.randperm(len(neg),device=neg.device)[:batch_size-len(pos)]]
    return torch.cat([pos,neg]),pos


def sphere_roi(maps,rois,size=7):
    """P2BFoV tangent-plane 14x14 samples -> 7x7, endpoint-correct wrap.

    rois are [batch, longitude+180, colatitude, FoVw,FoVh] in degrees.
    Local east/north basis follows p2bfov's bfov_roi_to_14x14_erp.
    """
    n=len(rois);result=maps[0].new_zeros(n,256,size,size)
    if not n:return result+sum(x.sum()*0 for x in maps)
    b=rois[:,1:];lon=torch.deg2rad(b[:,0]-180);lat=torch.deg2rad(90-b[:,1])
    c=torch.stack([lat.cos()*lon.cos(),lat.cos()*lon.sin(),lat.sin()],-1)
    east=torch.stack([-lon.sin(),lon.cos(),torch.zeros_like(lon)],-1)
    north=torch.stack([-lat.sin()*lon.cos(),-lat.sin()*lon.sin(),lat.cos()],-1)
    k=size*2;t=(torch.arange(k,device=b.device,dtype=b.dtype)+.5)/k*2-1
    v,u=torch.meshgrid(-t,t,indexing='ij')
    uw=torch.tan(torch.deg2rad(b[:,2].clamp(1e-4,179.9))/2)
    vh=torch.tan(torch.deg2rad(b[:,3].clamp(1e-4,179.9))/2)
    xyz=c[:,None,None]+uw[:,None,None,None]*u[None,:,:,None]*east[:,None,None]+vh[:,None,None,None]*v[None,:,:,None]*north[:,None,None]
    xyz=F.normalize(xyz,dim=-1);x=(torch.atan2(xyz[...,1],xyz[...,0])+math.pi)/(2*math.pi)
    y=torch.acos(xyz[...,2].clamp(-1+1e-7,1-1e-7))/math.pi
    # Match original tangent-plane area scale, with actual ERP width2048.
    scale=torch.sqrt(4*uw*vh)*2048/(2*math.pi)
    levels=torch.floor(torch.log2(scale/224+1e-6)).long().clamp(0,len(maps)-1)
    for level,feat in enumerate(maps):
        ids=(levels==level).nonzero().flatten()
        for chunk in ids.split(64):
            if not len(chunk):continue
            # Padding one periodic column on each side permits interpolation
            # across seam. align_corners=True matches endpoint-inclusive maps.
            batch_ids=rois[chunk,0].long()
            for batch_id in batch_ids.unique():
                group=chunk[batch_ids==batch_id]
                # Stack ROI grids along output height, sharing ONE image
                # feature tensor. Avoid N copies of the large ERP map.
                f=feat[batch_id:batch_id+1];w=f.shape[-1]
                f=torch.cat([f[...,-2:-1],f,f[...,1:2]],-1)
                gx=2*(x[group]*(w-1)+1)/(w+1)-1
                grid=torch.stack([gx,2*y[group]-1],-1).reshape(1,-1,k,2)
                sampled=F.grid_sample(f,grid,mode='bilinear',padding_mode='border',align_corners=True)
                sampled=sampled.reshape(256,len(group),k,k).permute(1,0,2,3)
                result[group]=F.avg_pool2d(sampled,2)
    return result


class SphericalRPN(nn.Module):
    def __init__(self):
        super().__init__();self.base=RetinaHead()
        # Only retain anchor generation and two lightweight RPN branches.
        del self.base.cls_tower,self.base.reg_tower,self.base.cls,self.base.reg
        self.conv=EndpointPeriodicConv(256,256,3,padding=1)
        self.objectness=EndpointPeriodicConv(256,9,1)
        self.reg=EndpointPeriodicConv(256,36,1);initialize(self)

    def forward(self,maps,targets=None):
        outputs=[];counts=[]
        for x in list(maps)+[self.base.extra(F.relu(maps[-1]))]:
            b,_,h,w=x.shape;f=F.relu(self.conv(x));a=self.base.anchors(h,w,x.device)
            valid=(a[:,2:]<180).all(-1)&(a[:,1]>0)&(a[:,1]<180)&(a[:,0]<360)
            c=self.objectness(f).permute(0,2,3,1).reshape(b,-1)[:,valid]
            r=self.reg(f).permute(0,2,3,1).reshape(b,-1,4)[:,valid]
            outputs.append((c,r,a[valid]));counts.append(int(valid.sum()))
        cls=torch.cat([o[0] for o in outputs],1);reg=torch.cat([o[1] for o in outputs],1);anchors=torch.cat([o[2] for o in outputs])
        lc=cls.sum()*0;lb=reg.sum()*0;proposals=[]
        for batch,(c,r) in enumerate(zip(cls,reg)):
            if targets is not None:
                gt=to_degrees(targets[batch]['bfov']);labels=torch.full_like(c,-1,dtype=torch.long)
                if len(gt):
                    with torch.no_grad():
                        iou=pairwise_iou(anchors,gt);best,assigned=iou.max(1)
                        labels[best<.3]=0;labels[best>=.7]=1
                        low=(iou==iou.max(0).values[None]).any(1);labels[low]=1
                    selected,pos=sample_indices(labels,256,.5)
                    lb=lb+F.smooth_l1_loss(r[pos],bbox2delta(anchors[pos],gt[assigned[pos]]),beta=1/9,reduction='sum')/max(len(selected),1)
                else:
                    labels.zero_();selected,pos=sample_indices(labels,256,.5)
                lc=lc+F.binary_cross_entropy_with_logits(c[selected],labels[selected].float(),reduction='sum')/max(len(selected),1)
            with torch.no_grad():
                bs=[];ss=[];ls=[];start=0
                for level,count in enumerate(counts):
                    idx=c[start:start+count].topk(min(2000 if self.training else 1000,count)).indices+start;start+=count
                    bs.append(delta2bbox(anchors[idx],r[idx]));ss.append(c[idx].sigmoid());ls.append(torch.full_like(idx,level))
                boxes=torch.cat(bs);scores=torch.cat(ss);levels=torch.cat(ls)
                keep=spherical_nms(boxes,scores,levels,.7,1000)
                proposals.append(boxes[keep])
        return proposals,dict(loss_rpn_cls=lc/len(cls),loss_rpn_bbox=lb/len(cls))


class RCNNHead(nn.Module):
    def __init__(self,cascade=False):
        super().__init__();self.cascade=cascade;self.rpn=SphericalRPN()
        stages=3 if cascade else 1
        self.roi_heads=nn.ModuleList([nn.Sequential(nn.Flatten(),nn.Linear(256*7*7,1024),nn.ReLU(),nn.Linear(1024,1024),nn.ReLU()) for _ in range(stages)])
        self.classifiers=nn.ModuleList([nn.Linear(1024,38) for _ in range(stages)])
        self.regressors=nn.ModuleList([nn.Linear(1024,37*4) for _ in range(stages)])
        for c,r in zip(self.classifiers,self.regressors):
            nn.init.normal_(c.weight,std=.01);nn.init.zeros_(c.bias);nn.init.normal_(r.weight,std=.001);nn.init.zeros_(r.bias)
        self.weights={'loss_rpn_cls':1.,'loss_rpn_bbox':1.}
        for stage in range(stages):
            for key in ['cls','bbox']:self.weights[f'loss_roi_{key}_{stage}']=[1.,.5,.25][stage]

    def forward(self,maps):return maps

    def roi_forward(self,maps,boxes,stage):
        rois=torch.cat([torch.cat([b.new_full((len(b),1),i),b],-1) for i,b in enumerate(boxes)])
        x=self.roi_heads[stage](sphere_roi(maps,rois))
        return self.classifiers[stage](x),self.regressors[stage](x).reshape(-1,37,4)

    def stds(self,stage):return [(.1,.1,.2,.2),(.05,.05,.1,.1),(1/30,1/30,1/15,1/15)][stage]

    def losses(self,maps,targets):
        proposals,losses=self.rpn(maps,targets)
        for stage in range(len(self.roi_heads)):
            boxes=[];labs=[];gts=[]
            for p,t in zip(proposals,targets):
                gt=to_degrees(t['bfov']);p=torch.cat([p,gt])
                if len(gt):
                    iou=pairwise_iou(p,gt);best,assigned=iou.max(1)
                    label=t['labels'][assigned]+1;label[best<(.5+.1*stage)]=0
                    selected,pos=sample_indices(label,512,.25);gts.append(gt[assigned[selected]])
                else:
                    label=torch.zeros(len(p),device=p.device,dtype=torch.long);selected,pos=sample_indices(label,512,.25);gts.append(torch.zeros_like(p[selected]))
                boxes.append(p[selected]);labs.append(label[selected])
            c,r=self.roi_forward(maps,boxes,stage);labels=torch.cat(labs);gt=torch.cat(gts);flat=torch.cat(boxes);pos=labels>0
            losses[f'loss_roi_cls_{stage}']=F.cross_entropy(c,labels) if len(labels) else c.sum()*0
            std=r.new_tensor(self.stds(stage))
            losses[f'loss_roi_bbox_{stage}']=F.smooth_l1_loss(r[pos,labels[pos]-1],bbox2delta(flat[pos],gt[pos])/std,beta=1.,reduction='sum')/max(len(labels),1) if pos.any() else r.sum()*0
            if stage+1<len(self.roi_heads):
                with torch.no_grad():
                    chosen=c[:,1:].argmax(1)
                    # Standard Cascade training: GT class for foreground,
                    # predicted foreground class only for background RoIs.
                    chosen=torch.where(pos,labels-1,chosen)
                    refined=delta2bbox(flat,r[torch.arange(len(r),device=r.device),chosen]*std)
                    proposals=list(refined.split([len(b) for b in boxes]))
        return losses

    @torch.no_grad()
    def predict(self,maps):
        proposals,_=self.rpn(maps);sums=None
        for stage in range(len(self.roi_heads)):
            c,r=self.roi_forward(maps,proposals,stage);prob=c.softmax(-1)[:,1:];sums=prob if sums is None else sums+prob
            flat=torch.cat(proposals);std=r.new_tensor(self.stds(stage))
            if stage+1<len(self.roi_heads):
                chosen=prob.argmax(1);refined=delta2bbox(flat,r[torch.arange(len(r),device=r.device),chosen]*std)
                proposals=list(refined.split([len(b) for b in proposals]))
        prob=sums/len(self.roi_heads);results=[];start=0
        for p in proposals:
            n=len(p);scores=prob[start:start+n];reg=r[start:start+n];start+=n
            ids=(scores>.05).nonzero();s=scores[ids[:,0],ids[:,1]];order=s.argsort(descending=True)[:1000];ids=ids[order];s=s[order]
            b=delta2bbox(p[ids[:,0]],reg[ids[:,0],ids[:,1]]*std);l=ids[:,1];keep=spherical_nms(b,s,l)
            results.append(dict(bfov=b[keep],scores=s[keep],labels=l[keep]))
        return results

"""ERP seam repair for endpoint-inclusive PaGeR feature grids; no source-library edits."""
import math,torch
from torch import nn
import torch.nn.functional as F

def yaw_roll(image,target,shift):
    width=image.shape[-1];shift=int(shift)%width
    image=torch.roll(image,shift,dims=-1);target=dict(target)
    if 'bfov' in target:
        box=target['bfov'].clone();box[:,0]=(box[:,0]+shift/width).remainder(1);target['bfov']=box
    target['yaw_shift_pixels']=torch.tensor(shift)
    return image,target

class YawDataset(torch.utils.data.Dataset):
    def __init__(self,base):self.base=base
    def __len__(self):return len(self.base)
    def __getitem__(self,i):
        x,t=self.base[i]
        shift=int(torch.randint(x.shape[-1],()).item()) if torch.rand(()).item()<.75 else 0
        return yaw_roll(x,t,shift)

class EndpointPeriodicConv(nn.Conv2d):
    def forward(self,x):
        ph,pw=self.padding
        assert self.stride==(1,1),'only duplicate-endpoint stride1 maps are supported'
        if pw:
            w=x.shape[-1];indices=torch.arange(-pw,w+pw,device=x.device).remainder(w-1)
            x=x.index_select(-1,indices)
        return F.conv2d(x,self.weight,self.bias,self.stride,(ph,0),self.dilation,self.groups)

class PeriodicPosition(nn.Module):
    """128 original latitude channels + 64 integer sine/cos longitude pairs."""
    def __init__(self,original):super().__init__();self.original=original
    def forward(self,nested):
        pos=self.original(nested);h,w=pos.shape[-2:]
        u=torch.linspace(0,1,w,device=pos.device,dtype=pos.dtype)
        # Explicit duplicate endpoint prevents floating point sine(2pi*k) error.
        phase=(2*math.pi)*torch.arange(1,65,device=pos.device,dtype=pos.dtype)[:,None]*u[None]
        lon=torch.stack([phase.sin(),phase.cos()],dim=1).reshape(128,w)
        lon=torch.cat([lon[:,:-1],lon[:,:1]],dim=-1)
        return torch.cat([pos[:,:128],lon[None,:,None,:].expand(len(pos),-1,h,-1)],dim=1)

def configure(model,head):
    receipt={'head':head,'grid':'ERP endpoint inclusive: x=j/(W-1),y=i/(H-1)','camera_encoder_frozen':True}
    if head=='detr':
        from .endpoint_msda import configure_endpoint_transformer
        from models.ops.modules.ms_deform_attn import MSDeformAttn
        from models.ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch
        from .ops import MSDeformAttnFunction
        receipt['periodic_msda_modules']=configure_endpoint_transformer(model.head.detector.transformer,MSDeformAttn,ms_deform_attn_core_pytorch,MSDeformAttnFunction)
        model.head.position=PeriodicPosition(model.head.position)
        receipt['position']='integer periodic longitude Fourier; original latitude encoding'
    else:
        receipt['convs']=[]
        for name,layer in model.head.named_modules():
            if name.startswith(('cls_tower','reg_tower','cls','reg')) and type(layer) is nn.Conv2d and layer.padding[1]:
                assert layer.stride==(1,1);layer.__class__=EndpointPeriodicConv;receipt['convs'].append(name)
        receipt['extra_stride2']='unchanged; entire extra level has invalid FoV anchors filtered as before'
        receipt['anchors']='endpoint aligned centers and angular pixel spacing; duplicate seam anchors retained then spherical NMS'
    return receipt

def seam_diagnostic(folder):
    """Reuse saved predictions. This is independent best-IoU coverage, not AP/recall."""
    import json,collections,numpy as np
    from .scoring import aligned,deg
    gt=json.loads((folder/'gt.json').read_text());pd=json.loads((folder/'predictions.json').read_text());gs=collections.defaultdict(list);ds=collections.defaultdict(list)
    for a in gt['annotations']:
        if not a.get('ignore') and not a.get('iscrowd'):gs[(a['image_id'],a['category_id'])].append(a)
    for a in pd['annotations']:
        if a['score']>=.3:ds[(a['image_id'],a['category_id'])].append(a)
    buckets={'all':[],'seam_center_15deg':[],'nonseam':[],'opposite_center_15deg':[]}
    for key,g in gs.items():
        d=sorted(ds[key],key=lambda a:-a['score'])[:100];best=np.zeros(len(g))
        if d:
            da=deg([a['bbox'] for a in d]);ga=deg([a['bbox'] for a in g]);a=np.repeat(da,len(g),axis=0);b=np.tile(ga,(len(d),1))
            iou=np.concatenate([aligned(a[i:i+65536],b[i:i+65536]) for i in range(0,len(a),65536)]).reshape(len(d),len(g));best=iou.max(axis=0)
        for a,x in zip(g,best):
            lon=abs(math.degrees(a['bbox'][0]));buckets['all'].append(float(x));buckets['seam_center_15deg' if lon>=165 else 'nonseam'].append(float(x))
            if lon<=15:buckets['opposite_center_15deg'].append(float(x))
    return {'definition':'score>=.3; per image/category top100; independent best IoU coverage not one-to-one recall or AP; GT-center proximity not exact BFoV crossing; class/size/content confounded','groups':{k:dict(GT=len(v),mean_best_same_class_iou=float(np.mean(v)) if v else None,fraction_GT_with_same_class_detection_iou_ge_05=float(np.mean(np.array(v)>=.5)) if v else None) for k,v in buckets.items()}}


class PairedYawDataset(torch.utils.data.Dataset):
    """Independent per-image/per-epoch RNG, invariant to detector RNG usage."""
    def __init__(self,base,seed):self.base=base;self.seed=seed;self.epoch=1
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        x,t=self.base[index]
        gen=torch.Generator().manual_seed(self.seed+self.epoch*100000+index)
        shift=int(torch.randint(x.shape[-1],(),generator=gen).item()) if torch.rand((),generator=gen).item()<.75 else 0
        return yaw_roll(x,t,shift)

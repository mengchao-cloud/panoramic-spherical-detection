"""Frozen, strictly loaded official PaGeR backbone and camera encoder."""
import os,sys,json
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open

ROOT=Path(os.environ['PAGER_RUN_ROOT'])
SOURCE=ROOT/'pager_repository'
for p in [SOURCE,SOURCE/'src']:
 if str(p) not in sys.path:sys.path.insert(0,str(p))
from depth_anything_3.model.dinov2.dinov2 import DinoV2
from depth_anything_3.model.cam_enc import CameraEnc
from src.utils.geometry_utils import erp_to_cubemap,cubemap_to_erp,get_cubemap_intrinsics_extrinsics

WEIGHT_SHA='6808a83ddd04e45f67b4da2d457b3cacaf11de25a84841fdcefcbe32cea6c3b0'

class FrozenPaGeR(nn.Module):
 def __init__(self, initialize=True):
  super().__init__()
  self.net=DinoV2(name='vitg',out_layers=[19,27,33,39],alt_start=13,qknorm_start=13,rope_start=13,cat_token=True)
  self.cam_enc=CameraEnc(dim_out=1536)
  if initialize:
   loaded={};ignored=[]
   receipt=json.loads((ROOT/'weights/model.safetensors.receipt.json').read_text())
   assert receipt['sha256']==WEIGHT_SHA and receipt['verified']
   with safe_open(ROOT/'weights/model.safetensors',framework='pt',device='cpu') as source:
    for module,prefix in [(self.cam_enc,'model.cam_enc.')]:
     selected={k[len(prefix):]:source.get_tensor(k) for k in source.keys() if k.startswith(prefix)}
     expected=module.state_dict()
     assert set(selected)==set(expected),(prefix,set(expected)-set(selected),set(selected)-set(expected))
     assert all(selected[k].shape==expected[k].shape for k in expected)
     module.load_state_dict(selected,strict=True,assign=True)
     loaded[prefix]=len(selected)
   checkpoint=ROOT/'weights/dinov2_vitg14_pretrain.pth'
   state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
   expected=self.net.pretrained.state_dict()
   matching={k:v for k,v in state.items() if k in expected and v.shape==expected[k].shape}
   missing=set(expected)-matching.keys()
   assert all(any(part in k.split('.') for part in {'q_norm','k_norm'}) or k.split('.')[-1]=='camera_token' for k in missing),sorted(missing)
   assert sum(v.numel() for v in matching.values())/sum(v.numel() for v in expected.values())>.99
   self.net.pretrained.load_state_dict(matching,strict=False)
   loaded['dinov2']=len(matching)
   loaded['new_parameters']=sorted(missing)
  self.requires_grad_(False);self.net.float();self.net.requires_grad_(True);self.cam_enc.float()
  from .view14 import cameras
  _,_,intrinsics,extrinsics=cameras(ROOT/'geometry.json',504)
  self.register_buffer('extrinsics',extrinsics,persistent=False);self.register_buffer('intrinsics',intrinsics,persistent=False)
  if initialize:
   self.audit=dict(weight_sha256=WEIGHT_SHA,camera_strict=True,loaded=loaded,vit_checkpoint=str(checkpoint),vit_sha256=(ROOT/'weights/dinov2_vitg14_pretrain.sha256').read_text().split()[0],normalization='official inference.py + dataloaders/_base.py ImageNet mean/std',face_size=504,out_layers=[19,27,33,39],frozen=False, camera_frozen=True, full_vit_unfrozen=True)
  else:
   self.audit={}
  from torch.utils.checkpoint import checkpoint
  import types
  transformer=self.net.pretrained
  original=transformer.process_attention
  def checked(this,x,block,attn_type='global',pos=None,attn_mask=None):
   if torch.is_grad_enabled():
    return checkpoint(lambda y:original(y,block,attn_type,pos=pos,attn_mask=attn_mask),x,use_reentrant=False)
   return original(x,block,attn_type,pos=pos,attn_mask=attn_mask)
  transformer.process_attention=types.MethodType(checked,transformer)
  self.eval()
 def train(self,mode=True):
  super().train(mode);self.cam_enc.eval();return self
 def forward(self,normalized_erp):
  # The dataset normalizes RGB using the author's batch inference protocol.
  from .view14 import cameras,input_grid,project
  r,fov,_,_=cameras(ROOT/'geometry.json',504)
  if not hasattr(self,'_view14_input_grid'):
   self._view14_input_grid=input_grid(r,fov,504,*normalized_erp.shape[-2:],normalized_erp.device)
  cubes=project(normalized_erp.float(),self._view14_input_grid)
  b,view_count=cubes.shape[:2]
  with torch.autocast(device_type=cubes.device.type,enabled=False):
   cameras=self.cam_enc(self.extrinsics[None].expand(b,-1,-1,-1),self.intrinsics[None].expand(b,-1,-1,-1),(504,504))
  with torch.autocast(device_type=cubes.device.type,dtype=torch.bfloat16,enabled=cubes.is_cuda):
   outputs=self.net(cubes.to(dtype=next(self.net.parameters()).dtype),cam_token=cameras,face_ids=torch.arange(view_count,device=cubes.device))
  features=[]
  for tokens,camera_tokens in outputs:
   assert tokens.shape[1:]==(view_count,1296,3072)
   features.append(tokens.permute(0,1,3,2).reshape(b,view_count,3072,36,36))
  return features

class PaGeRFeatureAdapter(nn.Module):
 """Trainable common projections; four depths resized to a detector pyramid."""
 def __init__(self):
  super().__init__()
  self.projections=nn.ModuleList([nn.Sequential(nn.Conv2d(3072,256,1),nn.GroupNorm(32,256)) for _ in range(4)])
  self.shapes=[(64,128),(32,64),(16,32),(8,16)]
 def forward(self,features):
  maps=[]
  for x,projection,(h,w) in zip(features,self.projections,self.shapes):
   b,s,c,fh,fw=x.shape
   cube=projection(x.reshape(b*s,c,fh,fw).float()).reshape(b,s,256,fh,fw)
   # Official projection uses float32 sampling, preserving the same face order.
   from .view14 import cameras,fusion_geometry,fuse
   if not hasattr(self,'_view14_grids'):self._view14_grids={}
   if (h,w) not in self._view14_grids:
    r,fov,_,_=cameras(ROOT/'geometry.json',504)
    self._view14_grids[(h,w)]=fusion_geometry(r,fov,h,w,cube.device)
   grid,mean,select,valid=self._view14_grids[(h,w)]
   mode=json.loads((ROOT/'finetune_config.json').read_text())['fusion']
   maps.append(fuse(cube.float(),grid,mean if mode=='mean' else select))
  return maps

"""Ten calibrated perspective views and deterministic ERP fusion.

Camera-to-world rotations and fixed FoVs are read from the experiment geometry.json. No labels, scores, or learnable selection.
"""
import json,math
from pathlib import Path
import torch
import torch.nn.functional as F

def cameras(path,size):
 g=json.loads(Path(path).read_text())
 r=torch.tensor(g['rotations'],dtype=torch.float32)
 fov=torch.tensor(g['fovs'],dtype=torch.float32)
 assert r.shape==(10,3,3) and len(fov)==10
 assert torch.allclose(r.transpose(-1,-2)@r,torch.eye(3).expand(len(r),-1,-1),atol=1e-6)
 k=torch.eye(3).repeat(len(r),1,1);k[:,0,0]=k[:,1,1]=(size/2)/torch.tan(torch.deg2rad(fov)/2)
 k[:,0,2]=k[:,1,2]=size/2
 ext=torch.eye(4).repeat(len(r),1,1);ext[:,:3,:3]=r.transpose(-1,-2)
 return r,fov,k,ext

def input_grid(r,fov,size,erp_h,erp_w,device):
 r=r.to(device);t=torch.tan(torch.deg2rad(fov.to(device))/2)
 y,x=torch.meshgrid((torch.arange(size,device=device)+.5)/size*2-1,(torch.arange(size,device=device)+.5)/size*2-1,indexing='ij')
 rays=torch.stack([x[None]*t[:,None,None],y[None]*t[:,None,None],torch.ones_like(x).expand(len(r),-1,-1)],-1)
 rays=torch.einsum('vij,vhwj->vhwi',r,rays);rays=F.normalize(rays,dim=-1)
 u=(torch.atan2(rays[...,0],rays[...,2])/(2*math.pi)+.5).remainder(1)
 v=.5-torch.asin(rays[...,1].clamp(-1,1))*(-1)/math.pi
 # ERP is extended by one periodic pixel on each horizontal side.
 gx=2*(u*erp_w+1)/(erp_w+2)-1;gy=v*2-1
 return torch.stack([gx,gy],-1)

def project(erp,grid):
 b,c,h,w=erp.shape
 views=grid.shape[0]
 wrapped=torch.cat([erp[...,-1:],erp,erp[...,:1]],-1)
 return F.grid_sample(wrapped[:,None].expand(-1,views,-1,-1,-1).reshape(b*views,c,h,w+2),grid[None].expand(b,-1,-1,-1,-1).reshape(b*views,*grid.shape[1:]),mode='bilinear',padding_mode='border',align_corners=False).reshape(b,views,c,*grid.shape[1:3])

def fusion_geometry(r,fov,h,w,device):
 # Keep the legacy detector's endpoint-inclusive ERP feature grid.
 lat,lon=torch.meshgrid(torch.linspace(math.pi/2,-math.pi/2,h,device=device),torch.linspace(-math.pi,math.pi,w,device=device),indexing='ij')
 world=torch.stack([lat.cos()*lon.sin(),-lat.sin(),lat.cos()*lon.cos()],-1)
 local=torch.einsum('vji,hwj->vhwi',r.to(device),world)
 depth=local[...,2];t=torch.tan(torch.deg2rad(fov.to(device))/2)[:,None,None]
 uv=local[...,:2]/depth.clamp_min(1e-8)[...,None]/t[...,None]
 valid=(depth>0)&(uv.abs()<=1+1e-6).all(-1)
 weights=valid.float();weights=weights/weights.sum(0).clamp_min(1)
 chosen=depth.masked_fill(~valid,-float('inf')).argmax(0)
 select=F.one_hot(chosen,num_classes=len(r)).permute(2,0,1).float()*valid.any(0)
 return uv,weights,select,valid

def fuse(features,grid,weights):
 b,s,c,h,w=features.shape;oh,ow=grid.shape[1:3]
 samples=F.grid_sample(features.reshape(b*s,c,h,w),grid[None].expand(b,-1,-1,-1,-1).reshape(b*s,oh,ow,2),mode='bilinear',padding_mode='border',align_corners=False).reshape(b,s,c,oh,ow)
 return (samples*weights[None,:,None]).sum(1)

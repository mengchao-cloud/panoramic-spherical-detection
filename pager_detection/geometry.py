"""Use the user's Sph2Pob transform; provide gradient-safe equivalent jitter.

Normalized BFoV is (longitude/360, colatitude/180, horizontal FoV/180,
vertical FoV/180). The external representation uses degrees, zero roll.
"""
import os
import sys
from pathlib import Path
import torch
from .ops import box_iou_rotated, diff_iou_rotated_2d

LIB = Path(os.environ['SPHERICAL_IOU_LIB'])
sys.path.insert(0, str(LIB))
from sph2pob_efficient import sph2pob_efficient


def to_degrees(boxes):
    return boxes * boxes.new_tensor([360., 180., 180., 180.])


def from_degrees(boxes):
    return boxes / boxes.new_tensor([360., 180., 180., 180.])


def circular_l1(a, b):
    """Broadcasting element-wise distance; endpoints in longitude are adjacent."""
    delta = (a - b).abs()
    lon = torch.remainder(delta[..., :1], 1.)
    return torch.cat([torch.minimum(lon, 1. - lon), delta[..., 1:]], -1)


def _clamp_columns(x, lo, hi):
    lo = x.new_tensor(lo); hi = x.new_tensor(hi)
    return torch.maximum(torch.minimum(x, hi), lo)


def projected_pairs(a, b):
    """Same perturbation and projection as fuchenyue/lib, without in-place writes."""
    eps = 1e-4 * 1.2345678
    a = torch.cat([a, a.new_zeros((len(a), 1))], -1)
    b = torch.cat([b, b.new_zeros((len(b), 1))], -1)
    mask = ((a - b).abs() < eps).any(-1, keepdim=True)
    a = a - mask.to(a.dtype) * (2 * eps)
    b = b + mask.to(b.dtype) * eps
    a = _clamp_columns(a, [2*eps]*4+[-360+2*eps], [360-eps,180-eps,180-eps,180-eps,360-eps])
    b = _clamp_columns(b, [eps]*4+[-360+eps], [360-2*eps,180-2*eps,180-2*eps,180-2*eps,360-2*eps])
    a,b = sph2pob_efficient(a,b,rbb_angle_version='rad',rbb_edge='arc',rbb_angle='equator')
    mask = ((a[:, [0,2,3,4]] - b[:, [0,2,3,4]]).abs() < eps).any(-1, keepdim=True)
    a = a + mask.to(a.dtype) * a.new_tensor([eps,eps,2*eps,2*eps,eps])
    b = b + mask.to(b.dtype) * b.new_tensor([2*eps,2*eps,eps,eps,5*eps])
    eps = 1e-3 * 1.2345678
    mask = (a[:, 4:] - b[:, 4:]).abs() < eps
    a = a + mask.to(a.dtype) * a.new_tensor([0.,0.,0.,0.,eps])
    b = b + mask.to(b.dtype) * b.new_tensor([0.,0.,0.,0.,2*eps])
    a = _clamp_columns(a, [-float('inf'),-float('inf'),2*eps/10,2*eps/10,-2*torch.pi+2*eps], [float('inf')]*4+[2*torch.pi-eps])
    b = _clamp_columns(b, [-float('inf'),-float('inf'),eps/10,eps/10,-2*torch.pi+eps], [float('inf')]*4+[2*torch.pi-2*eps])
    return a,b


@torch.no_grad()
def pairwise_iou(a, b):
    """Non-differentiable assignment/evaluation IoU, input degrees."""
    if not len(a) or not len(b):return a.new_zeros((len(a), len(b)))
    result=[]
    for start in range(0,len(a)*len(b),65536):
        ids=torch.arange(start,min(start+65536,len(a)*len(b)),device=a.device)
        x,y=projected_pairs(a[torch.div(ids,len(b),rounding_mode='floor')],b[ids%len(b)])
        result.append(box_iou_rotated(x,y,'iou',aligned=True,clockwise=True).clamp(0,1))
    return torch.cat(result).reshape(len(a),len(b))


def differentiable_iou(a, b):
    """Aligned overlap for regression; CUDA differentiable rotated intersection."""
    if not len(a):return a.sum(-1)
    x,y=projected_pairs(a,b)
    return diff_iou_rotated_2d(x[None],y[None])[0].clamp(0,1)

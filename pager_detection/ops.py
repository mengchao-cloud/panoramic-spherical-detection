import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from .ops_native import ext_module
from .vendor.box_iou_rotated import box_iou_rotated
from .vendor.diff_iou_rotated import diff_iou_rotated_2d

class MSDeformAttnFunction(Function):
 @staticmethod
 def forward(ctx,value,shapes,starts,locations,weights,step):
  value=value.contiguous();locations=locations.contiguous();weights=weights.contiguous()
  ctx.step=step;ctx.save_for_backward(value,shapes,starts,locations,weights)
  return ext_module.ms_deform_attn_forward(value,shapes,starts,locations,weights,step)
 @staticmethod
 @once_differentiable
 def backward(ctx,grad):
  v,s,l,p,w=ctx.saved_tensors;gv=torch.zeros_like(v);gp=torch.zeros_like(p);gw=torch.zeros_like(w)
  ext_module.ms_deform_attn_backward(v,s,l,p,w,grad.contiguous(),gv,gp,gw,ctx.step)
  return gv,None,None,gp,gw,None

def enable_native_attention():
 import models.ops.modules.ms_deform_attn as module
 module.MSDeformAttnFunction=MSDeformAttnFunction;module.MSDA=ext_module

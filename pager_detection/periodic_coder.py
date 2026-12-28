"""Isolated proposal for RetinaNet longitude seam handling; baseline is unchanged."""
import torch
from .vendor.retina_coder import bbox2delta as original_encode
from .vendor.retina_coder import delta2bbox as original_decode


def bbox2delta(proposals, gt, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.)):
    adjusted = gt.clone()
    difference = torch.remainder(gt[..., 0]-proposals[..., 0]+180., 360.)-180.
    adjusted[..., 0] = proposals[..., 0] + difference
    return original_encode(proposals, adjusted, means=means, stds=stds)


def delta2bbox(rois, deltas, means=(0., 0., 0., 0.), stds=(1., 1., 1., 1.), **kwargs):
    kwargs.pop('clip_border', None)
    boxes = original_decode(rois, deltas, means=means, stds=stds, clip_border=False, **kwargs)
    if not boxes.numel():
        return boxes
    groups = boxes.reshape(*boxes.shape[:-1], -1, 4)
    eps = 1e-7
    longitude = torch.remainder(groups[..., :1], 360.)
    others = groups[..., 1:].clamp(eps, 180.-eps)
    return torch.cat([longitude, others], dim=-1).reshape_as(boxes)

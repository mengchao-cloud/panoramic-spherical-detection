import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from models.deformable_detr import DeformableDETR, SetCriterion
from models.backbone import build_backbone
from models.deformable_transformer import build_deforamble_transformer
from .geometry import to_degrees, circular_l1, pairwise_iou, differentiable_iou


def enable_mmcv_attention():
    """Select the already-installed CUDA operator in this process only."""
    from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction
    import models.ops.modules.ms_deform_attn as module
    module.MSDeformAttnFunction = MultiScaleDeformableAttnFunction
    module.MSDA = 'mmcv_cuda'
    # Torch 1.12/CUDA 11.3 cannot JIT the integer prod kernel on Ada.
    # The tensor is Nx2, so explicit H*W is mathematically identical.
    import inspect,textwrap
    import models.deformable_transformer as tr
    source=textwrap.dedent(inspect.getsource(tr.DeformableTransformer.forward))
    if 'spatial_shapes.prod(1)' in source:
        source=source.replace('spatial_shapes.prod(1)','(spatial_shapes[:, 0] * spatial_shapes[:, 1])')
        namespace=dict(vars(tr));exec(compile(source,'<panorama_shape_product_compat>','exec'),namespace)
        tr.DeformableTransformer.forward=namespace['forward']


class PanoramaDETR(DeformableDETR):
    def forward(self, samples):
        outputs=super().forward(samples)
        outputs['pred_bfov']=outputs.pop('pred_boxes')
        for row in outputs.get('aux_outputs',[]):row['pred_bfov']=row.pop('pred_boxes')
        return outputs


class SphericalMatcher(nn.Module):
    def __init__(self, cost_class=2., cost_bfov=5., cost_iou=2., alpha=.25):
        super().__init__();self.cost_class=cost_class;self.cost_bfov=cost_bfov;self.cost_iou=cost_iou;self.alpha=alpha

    @torch.no_grad()
    def forward(self, outputs, targets):
        result=[]
        for logits,boxes,t in zip(outputs['pred_logits'],outputs['pred_bfov'],targets):
            if not len(t['labels']):
                result.append((torch.empty(0,dtype=torch.int64),torch.empty(0,dtype=torch.int64)));continue
            prob=logits.sigmoid();alpha=self.alpha
            neg=(1-alpha)*prob**2*(-(1-prob+1e-8).log())
            pos=alpha*(1-prob)**2*(-(prob+1e-8).log())
            classification=pos[:,t['labels']]-neg[:,t['labels']]
            distance=circular_l1(boxes[:,None],t['bfov'][None]).sum(-1)
            iou=pairwise_iou(to_degrees(boxes),to_degrees(t['bfov']))
            cost=self.cost_class*classification+self.cost_bfov*distance-self.cost_iou*iou
            if not torch.isfinite(cost).all():raise FloatingPointError('Nonfinite spherical matching cost')
            i,j=linear_sum_assignment(cost.cpu().numpy())
            result.append((torch.as_tensor(i,dtype=torch.int64),torch.as_tensor(j,dtype=torch.int64)))
        return result


class SphericalCriterion(SetCriterion):
    def loss_boxes(self, outputs, targets, indices, num_boxes):
        idx=self._get_src_permutation_idx(indices)
        src=outputs['pred_bfov'][idx]
        gt=torch.cat([t['bfov'][j] for t,(_,j) in zip(targets,indices)],0)
        l1=circular_l1(src,gt).sum()/num_boxes
        iou=(1-differentiable_iou(to_degrees(src),to_degrees(gt))).sum()/num_boxes
        return dict(loss_bfov=l1,loss_sph_iou=iou)

    @torch.no_grad()
    def loss_cardinality(self,outputs,targets,indices,num_boxes):
        count=(outputs['pred_logits'].sigmoid().amax(-1)>.5).sum(1).float()
        truth=count.new_tensor([len(t['labels']) for t in targets])
        return dict(cardinality_error=(count-truth).abs().mean())


class BFoVPostProcess(nn.Module):
    @torch.no_grad()
    def forward(self, outputs):
        logits=outputs['pred_logits'];prob=logits.sigmoid();k=min(100,prob.shape[1]*prob.shape[2])
        scores,indices=prob.flatten(1).topk(k,1);queries=torch.div(indices,prob.shape[2],rounding_mode='floor');labels=indices%prob.shape[2]
        bfov=outputs['pred_bfov'].gather(1,queries[...,None].expand(-1,-1,4))
        return [dict(scores=s,labels=l,bfov=to_degrees(b)) for s,l,b in zip(scores,labels,bfov)]


def build(args):
    if args.with_box_refine or args.two_stage:
        raise ValueError('This minimal BFoV baseline uses the official one-stage/no-refinement variant; BFoV sizes cannot be reused as planar attention reference extents.')
    if args.masks:raise ValueError('This BFoV detector does not implement segmentation')
    enable_mmcv_attention()
    backbone=build_backbone(args);transformer=build_deforamble_transformer(args)
    model=PanoramaDETR(backbone,transformer,num_classes=args.num_classes,num_queries=args.num_queries,num_feature_levels=args.num_feature_levels,aux_loss=args.aux_loss,with_box_refine=False,two_stage=False)
    matcher=SphericalMatcher(args.set_cost_class,args.set_cost_bbox,args.set_cost_giou,args.focal_alpha)
    weights=dict(loss_ce=args.cls_loss_coef,loss_bfov=args.bbox_loss_coef,loss_sph_iou=args.giou_loss_coef)
    if args.aux_loss:
        weights.update({k+'_'+str(i):v for i in range(args.dec_layers-1) for k,v in list(weights.items())})
    criterion=SphericalCriterion(args.num_classes,matcher,weights,['labels','boxes','cardinality'],args.focal_alpha)
    return model,criterion,BFoVPostProcess()

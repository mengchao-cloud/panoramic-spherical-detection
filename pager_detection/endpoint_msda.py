"""Isolated prototype, not installed into any training package.

All references passed to this module are physical normalized longitude/colatitude.
Encoder reference generation MUST be replaced with endpoint_encoder_references.
This keeps latitude padding zero; it does not implement pole reflection.
"""
import torch
import torch.nn.functional as F
import types


def endpoint_encoder_references(shapes, device=None, dtype=torch.float32):
    refs=[]
    for h,w in shapes.tolist():
        x=torch.linspace(0,1,w,device=device,dtype=dtype) if w>1 else torch.full((1,),.5,device=device,dtype=dtype)
        y=torch.linspace(0,1,h,device=device,dtype=dtype) if h>1 else torch.full((1,),.5,device=device,dtype=dtype)
        yy,xx=torch.meshgrid(y,x,indexing='ij')
        refs.append(torch.stack([xx,yy],-1).reshape(-1,2))
    return torch.cat(refs)[None,:,None,:].expand(1,-1,len(shapes),-1)


def make_endpoint_msda_class(base_class, cpu_core, native_function=None):
    class EndpointMSDeformAttn(base_class):
        def forward(self,query,reference_points,input_flatten,input_spatial_shapes,input_level_start_index,input_padding_mask=None):
            if reference_points.shape[-1]!=2:
                raise ValueError('Prototype only supports physical 2D references, no box-size references')
            n,lq,_=query.shape
            if int((input_spatial_shapes[:,0]*input_spatial_shapes[:,1]).sum())!=input_flatten.shape[1]:
                raise ValueError('Spatial shapes do not match flattened values')
            value=self.value_proj(input_flatten)
            if input_padding_mask is not None:
                value=value.masked_fill(input_padding_mask[...,None],0)
            value=value.view(n,-1,self.n_heads,self.d_model//self.n_heads)
            offsets=self.sampling_offsets(query).view(n,lq,self.n_heads,self.n_levels,self.n_points,2)
            weights=F.softmax(self.attention_weights(query).view(n,lq,self.n_heads,-1),-1)
            weights=weights.view(n,lq,self.n_heads,self.n_levels,self.n_points)
            # Same radial initialization in feature-pixel units; physical spacing
            # is 1/(W-1),1/(H-1) on endpoint-inclusive maps.
            wh=input_spatial_shapes[:,[1,0]].to(query)
            physical=reference_points[:,:,None,:,None,:]+offsets/(wh-1).clamp_min(1)[None,None,None,:,None,:]
            x=(physical[...,0].remainder(1)*(wh[:,0]-1)[None,None,None,:,None]+.5)/wh[:,0][None,None,None,:,None]
            y=(physical[...,1]*(wh[:,1]-1)[None,None,None,:,None]+.5)/wh[:,1][None,None,None,:,None]
            locations=torch.stack([x,y],-1)
            if native_function is not None and value.is_cuda:
                output=native_function.apply(value,input_spatial_shapes,input_level_start_index,locations,weights,self.im2col_step)
            else:
                output=cpu_core(value,input_spatial_shapes,locations,weights)
            return self.output_proj(output)
    return EndpointMSDeformAttn


def configure_endpoint_transformer(transformer, base_class, cpu_core, native_function=None):
    """Configure only an isolated transformer instance; no global monkey-patch.

    Restricted to existing PaGeR ERP maps: no image padding, box refinement or
    two-stage proposals. Unsupported paths fail explicitly.
    """
    if transformer.two_stage or transformer.decoder.bbox_embed is not None:
        raise ValueError('Endpoint prototype requires one-stage/no-refinement')
    candidate=make_endpoint_msda_class(base_class,cpu_core,native_function)
    count=0
    for module in transformer.modules():
        if isinstance(module,base_class):
            module.__class__=candidate
            count+=1
    def references(self,spatial_shapes,valid_ratios,device):
        if not torch.equal(valid_ratios,torch.ones_like(valid_ratios)):
            raise ValueError('Prototype requires complete unpadded ERP maps')
        refs=endpoint_encoder_references(spatial_shapes,device=device,dtype=valid_ratios.dtype)
        return refs.expand(len(valid_ratios),-1,-1,-1)
    transformer.encoder.get_reference_points=types.MethodType(references,transformer.encoder)
    return count

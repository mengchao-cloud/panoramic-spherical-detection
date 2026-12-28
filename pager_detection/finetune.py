import os,json,time,math,random,argparse,traceback,itertools
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler
from .common import *
from .backbone import FrozenPaGeR
from .heads import Detector
from .data import Indoor360
from .evaluate import evaluate
from .seam import PairedYawDataset,configure,seam_diagnostic

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    cfg=json.loads((ROOT/'finetune_config.json').read_text());head=cfg['head'];seed=cfg['seed'];torch.set_num_threads(4);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.90,0);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    out=ROOT/'experiments'/head;out.mkdir(parents=True,exist_ok=True);raw=RECORD_ROOT/cfg['record']/'raw'
    if not args.preflight:assert not (out/'training_metrics.jsonl').exists(),'No automatic restart'
    def progress(phase,epoch,**kw):
        if not args.preflight:write(raw/'progress.json',dict(state='running',phase=phase,step=step,steps=step,epoch=epoch,total_steps=582*cfg['epochs'],stop_policy=cfg['stop_policy'],updated_at=time.time(),**kw))
    step=0;progress('loading_best_and_seam_repair',0)
    backbone=FrozenPaGeR().cuda();model=Detector(head).cuda()
    witness=backbone.net.pretrained.blocks[0].attn.qkv.weight
    source_meta=backbone.audit
    repair={'spherical_heads':'classic_heads.py','periodic_convolution':True,'sphere_roi':False}
    assert all(p.requires_grad for p in backbone.net.parameters()) and not any(p.requires_grad for p in backbone.cam_enc.parameters())
    groups=[dict(params=list(backbone.net.parameters()),lr=cfg['backbone_lr'],name='vit_all')]
    for offset in [False,True]:
        ps=[p for n,p in model.named_parameters() if (head=='detr' and any(k in n for k in ['reference_points','sampling_offsets']))==offset]
        if ps:groups.append(dict(params=ps,lr=cfg['offset_lr'] if offset else cfg['head_lr'],name='offset' if offset else 'head'))
    opt=torch.optim.AdamW(groups,weight_decay=1e-4,foreach=False);params=[p for g in groups for p in g['params']];base_lrs=[g['lr'] for g in groups]
    data=PairedYawDataset(Indoor360(DATA/'train_full.json',IMAGES/'train2017',SHAPE),seed);gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(data,batch_size=1,sampler=RandomSampler(data,generator=gen),generator=gen,num_workers=0,pin_memory=True,collate_fn=collate)
    before=witness.detach().clone() if args.preflight else None;head_w=next(model.parameters());head_before=head_w.detach().clone() if args.preflight else None;history=[];best=-float('inf');start=time.time();decay_steps=math.ceil(len(data)/4)*cfg['schedule_decay_epochs']
    initialization=dict(source_checkpoint=backbone.audit['vit_checkpoint'],source_sha256=backbone.audit['vit_sha256'],source=source_meta,backbone=backbone.audit,repair=repair,seed=seed,optimizer_reset=True,preflight_discarded=True,config=cfg)
    if not args.preflight:write(out/'initialization.json',initialization);write(out/'config.json',cfg)
    def save(path,epoch):
        tmp=path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),backbone=backbone.state_dict(),optimizer=opt.state_dict(),rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all(),sampler_rng=gen.get_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),epoch=epoch,step=step,backbone_frozen=False,config=cfg),tmp);tmp.replace(path)
    for epoch in range(1,cfg['epochs']+1):
        data.epoch=epoch;model.train();backbone.train();opt.zero_grad(set_to_none=True);acc={};count=0;shifts=[];image_ids=[];group_tick=time.time()
        for idx,(x,targets) in enumerate(loader):
            tick=time.time();image_ids.append(int(targets[0]['image_id']));shifts.append(int(targets[0]['yaw_shift_pixels']));x=x.cuda(non_blocking=True);targets=[{k:v.cuda(non_blocking=True) for k,v in t.items()} for t in targets]
            features=backbone(x);losses=model.losses(model(features),targets);loss=sum(v*model.weights[k] for k,v in losses.items() if k in model.weights)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            group_size=min(4,len(loader)-(idx//4)*4);(loss/group_size).backward();count+=1
            for k,v in losses.items():acc[k]=acc.get(k,0.)+float(v.detach())/group_size
            acc['total_loss']=acc.get('total_loss',0.)+float(loss.detach())/group_size
            if count!=group_size:continue
            step+=1;norm=torch.nn.utils.clip_grad_norm_(params,.1,error_if_nonfinite=True)
            assert witness.grad is not None and torch.isfinite(witness.grad).all()
            grad=float(witness.grad.float().norm());assert grad>0
            fraction=min(1.,max(0.,step-cfg['warmup_steps'])/max(1,decay_steps-cfg['warmup_steps']))
            multiplier=min(1.,step/cfg['warmup_steps'])*(cfg['lr_floor_ratio']+(1-cfg['lr_floor_ratio'])*.5*(1+math.cos(math.pi*fraction)))
            for g,lr in zip(opt.param_groups,base_lrs):g['lr']=lr*multiplier
            opt.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
            row=dict(acc,step=step,epoch=epoch,batch_size=count,micro_batch=1,accumulation=count,backbone_gradient_norm=grad,gradient_norm=float(norm),gradient_definition='gradient_norm preclip full model; backbone_gradient_norm postclip first qkv witness only',backbone_lr=opt.param_groups[0]['lr'],head_lr=opt.param_groups[1]['lr'],image_ids=image_ids,yaw_shift_pixels=shifts,seconds=time.time()-group_tick,elapsed_seconds=time.time()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            print(json.dumps(row),flush=True)
            if args.preflight:
                if step==2:
                    change=float((witness.detach()-before).abs().max());hchange=float((head_w.detach()-head_before).abs().max());assert change>0 and hchange>0
                    write(ROOT/'gpu_preflight.json',dict(passed=True,steps=2,micro_steps=8,backbone_update_max=change,head_update_max=hchange,trainable_vit_parameters=sum(p.numel() for p in backbone.net.parameters() if p.requires_grad),row=row,source_sha256=backbone.audit['vit_sha256'],source=source_meta,repair=repair,disposable=True));return
            else:
                for dest in [out/'training_metrics.jsonl',raw/'training_metrics.jsonl']:
                    with dest.open('a') as f:f.write(json.dumps(row)+'\n')
                progress('training',epoch,losses=row)
            acc={};count=0;shifts=[];image_ids=[];group_tick=time.time()
            if (out/'stop_request.json').exists():
                save(out/'stopped.pth',epoch);write(out/'exit.json',dict(code=0,completed=False,reason='explicit_user_stop_request',step=step,epoch=epoch));write(raw/'progress.json',dict(state='stopped',phase='stopped_by_request',step=step,steps=step,epoch=epoch,total_steps=0));return
        if epoch % cfg['validation_every_epochs']:
            continue
        save(out/'last.pth',epoch);folder=out/'validation'/str(epoch);folder.mkdir(parents=True,exist_ok=True)
        # The exact evaluated inode survives later atomic last replacements.
        os.link(out/'last.pth',folder/'checkpoint.pth');checkpoint_sha=sha(folder/'checkpoint.pth')
        backbone.eval();model.eval();progress('validating',epoch)
        metric=evaluate(backbone,model,folder,1,progress=lambda n,t:progress('validating',epoch,completed_images=n,evaluation_images=t));metric.update(epoch=epoch,step=step,checkpoint_sha256=checkpoint_sha)
        diagnostic=seam_diagnostic(folder);write(folder/'seam_diagnostic.json',diagnostic);metric['seam_center_15deg']=diagnostic['groups']['seam_center_15deg'];write(folder/'metrics.json',metric);history.append(metric)
        for dest in [out/'periodic_detection_metrics.json',raw/'periodic_detection_metrics.json']:write(dest,dict(rows=history))
        write(raw/'seam_diagnostic.json',dict(epoch=epoch,step=step,**diagnostic))
        # Record compatibility with existing renderer; no score manipulation.
        if metric['AP']>best:
            best=metric['AP'];best_link=out/'best.pth';best_link.unlink(missing_ok=True);os.link(folder/'checkpoint.pth',best_link);write(out/'best.json',dict(epoch=epoch,step=step,AP=best,sha256=sha(out/'best.pth'),prediction_sha256=metric['prediction_sha256'],evaluated_checkpoint=str(folder/'checkpoint.pth'),evaluated_checkpoint_sha256=checkpoint_sha))
        write(out/'latest_evaluated.json',dict(epoch=epoch,step=step,checkpoint=str(folder/'checkpoint.pth'),sha256=checkpoint_sha,metric=metric,latest_training_weight_evaluated=True))
        # Fixed shared budget across four arms.
    write(out/'exit.json',dict(code=0,completed=True,epoch=cfg['epochs'],step=step))
    write(raw/'progress.json',dict(state='completed',phase='completed',step=step,steps=step,epoch=cfg['epochs'],total_steps=582*cfg['epochs']))

if __name__=='__main__':
    try:main()
    except Exception:
        error=traceback.format_exc();cfg=json.loads((ROOT/'finetune_config.json').read_text())
        if '--preflight' not in __import__('sys').argv:
            write(ROOT/'experiments'/cfg['head']/'exit.json',dict(code=1,completed=False,error=error,time=time.time()));write(RECORD_ROOT/record(cfg['head'])/'raw/progress.json',dict(state='failed',phase='failed',error=error,updated_at=time.time()))
        raise

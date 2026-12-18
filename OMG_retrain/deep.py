from common import *
from data import Data,inputs
import torch,random,time,gc
from torch import nn
from torch.nn import functional as F
from Lab_04.code.losses import ccc_loss
from Lab_04.code.pretrained_net import build_model as frame_model
from Lab_05.code.model import build_model as video_model
from Lab_06.code.stp_net import STPNet


WEIGHT=ROOT/'shared_models'/'resnet18-f37072fd.pth'
SHA='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
def variants(n):
    cfg=config(n)
    options=cfg.pop('variants')
    configs={k:{**cfg,**v} for k,v in options.items()}
    if n in (4,5):
        for setup in configs.values():
            setup['layout']='contiguous'
    if n==4:
        for loss in ('mse','ccc'):
            configs['transfer_'+loss]=dict(cfg,loss=loss,epochs=20,learning_rate=.0001,
                transfer=True,weights_sha256=SHA,freeze_through='layer2',dropout=.3,
                frames_per_clip=12,patience=5,rotation=7,contrast=.15,brightness=.08)
    return configs

def build(n,cfg):
    model={4:frame_model,5:video_model,6:STPNet}[n]()
    if cfg.get('transfer'):
        assert sha(WEIGHT)==SHA
        state=torch.load(WEIGHT,map_location='cpu',weights_only=True)
        state.pop('fc.weight')
        state.pop('fc.bias')
        missing,extra=model.load_state_dict(state,strict=False)
        assert not extra and set(missing)=={'fc.weight','fc.bias'}
        model.fc=nn.Sequential(nn.Dropout(cfg['dropout']),model.fc)
        for block in frozen(model):block.requires_grad_(False)
    if cfg.get('layout')=='contiguous':
        return model.cuda().to(memory_format=torch.contiguous_format)
    return model.cuda().to(memory_format=torch.channels_last)

def frozen(model):
    return model.conv1,model.bn1,model.layer1,model.layer2

def run(model,data,cfg,order,opt=None,scaler=None):
    train=opt is not None
    model.train(train)
    if train and cfg.get('transfer'):
        for block in frozen(model):block.eval()
    predictions=[]
    loss_fn=ccc_loss if cfg['loss']=='ccc' else F.mse_loss
    accum=torch.zeros((),device='cuda')
    start=time.monotonic()
    with torch.set_grad_enabled(train):
        for i,(x,t,extra) in enumerate(data.batches(order,cfg,train)):
            x=inputs(x.cuda(non_blocking=True),train,cfg)
            t=t.cuda(non_blocking=True)
            extra=[a.cuda(non_blocking=True) for a in extra]
            if train: opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                p=model(x,*extra)
            loss=loss_fn(p.float(),t)
            if train:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else: predictions.append(p.float())
            accum+=loss.detach()*len(t)
            if train and (i+1)%500==0:
                print('  batch',i+1,'elapsed',round(time.monotonic()-start,1),'loss',float(accum)/((i+1)*len(t)),flush=True)
    value=float(accum)/len(order)
    if not np.isfinite(value):raise ValueError('Non-finite loss')
    return value,None if train else torch.cat(predictions).cpu().numpy()

def evaluate(model,data,cfg):
    _,p=run(model,data,cfg,np.arange(data.num))
    y=data.samples
    pooled=data.pool(p)
    stats={'samples':regression_metrics(y,p),'clips':regression_metrics(data.target,pooled)}
    stats['mean_ccc']=mean_metric(stats['clips'],'ccc')
    stats['mean_mse']=mean_metric(stats['clips'],'mse')
    stats['sample_mse']=mean_metric(stats['samples'],'mse')
    return stats,p,pooled

def save_preds(path,ds,p,pooled):
    np.savez_compressed(path,clip_ids=ds.ids,counts=ds.counts,clip_target=ds.target,
                        clip_prediction=pooled,target=ds.samples,prediction=p)

def fit(n,name,cfg,train,valid):
    out=folder(n)/name
    out.mkdir(exist_ok=True)
    spec={'name':name,'config':cfg,'split_sha256':hashes,'selection':'max validation clip mean CCC'}
    old=out/'latest.pt'
    best=out/'best.pt'
    seed=cfg['seed']
    torch.manual_seed(seed)
    model=build(n,cfg)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],
                          weight_decay=cfg['weight_decay'],fused=True)
    scaler=torch.amp.GradScaler('cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
    history=[]
    if old.exists():
        state=torch.load(old,map_location='cpu',weights_only=False)
        assert state['spec']==spec
        for obj,key in ((model,'model'),(opt,'optimizer'),(scaler,'scaler'),(sched,'schedule')):
            obj.load_state_dict(state[key])
        history=state['history']
        if history and next(iter(history[0]['validation']['clips']))=='valence':
            history=legacy_history(history)
        del state
    dump(out/'spec.json',spec)
    print('Lab',n,name,'resume after',len(history),flush=True)
    def winner():
        return max(history,key=lambda r:r['validation']['mean_ccc'])
    for epoch in range(len(history)+1,cfg['epochs']+1):
        if history and len(history)-winner()['epoch']>=cfg.get('patience',999):break
        begin=time.monotonic()
        torch.manual_seed(seed+epoch)
        random.seed(seed+epoch)
        rng=np.random.default_rng(seed+epoch)
        order=rng.permutation(train.subset(cfg['frames_per_clip'],rng) if cfg.get('transfer') else train.num)
        lr=opt.param_groups[0]['lr']
        loss,_=run(model,train,cfg,order,opt,scaler)
        val,p,pooled=evaluate(model,valid,cfg)
        # Same fixed stratified train frames for all Lab 4 comparisons, no dropout or augmentation.
        probe=None
        if n==4:
            idx=train.subset(6)
            _,probe_p=run(model,train,cfg,idx)
            probe=regression_metrics(train.samples[idx],probe_p)
        sched.step()
        row=dict(epoch=epoch,lr=lr,train_loss=loss,samples=len(order),validation=val,train_probe=probe,
                 seconds=time.monotonic()-begin)
        history.append(row)
        if winner()['epoch']==epoch:
            save_checkpoint(best,dict(spec=spec,model=model.state_dict(),epoch=epoch))
            save_preds(out/'validation.npz',valid,p,pooled)
        save_checkpoint(old,dict(spec=spec,model=model.state_dict(),history=history,optimizer=opt.state_dict(),
                                 schedule=sched.state_dict(),scaler=scaler.state_dict()))
        dump(out/'history.json',history)
        print(name,epoch,'train %.5f val_frame_MSE %.5f clip_MSE %.5f CCC %.4f best %d elapsed %.1f s'%
             (loss,val['sample_mse'],val['mean_mse'],val['mean_ccc'],winner()['epoch'],row['seconds']),flush=True)
    return dict(**spec,best=winner(),last=history[-1])

def test_models(n,selection):
    test=Data('test',n)
    for name,record in selection['variants'].items():
        cfg=record['config']
        out=folder(n)/name
        state=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        assert state['epoch']==record['best']['epoch'] and state['spec']['split_sha256']==hashes
        model=build(n,cfg)
        model.load_state_dict(state['model'])
        stats,p,pooled=evaluate(model,test,cfg)
        save_preds(out/'test.npz',test,p,pooled)
        record['test']=stats
        print('test',name,stats['mean_ccc'],stats['mean_mse'],flush=True)
        del model
    dump(folder(n)/'metrics.json',selection)

def main(n):
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('high')
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    cfgs=variants(n)
    dump(folder(n)/'protocol.json',dict(models=cfgs,split_sha256=hashes,
         selection='highest mean of both validation clip CCCs, earliest tie'))
    train=Data('train',n)
    valid=Data('validation',n)
    selection={'variants':{},'torch':str(torch.__version__),'device':torch.cuda.get_device_name()}
    order=['transfer_mse','transfer_ccc','mse','ccc'] if n==4 else list(cfgs)
    for name in order:
        result=fit(n,name,cfgs[name],train,valid)
        selection['variants'][name]=result
        gc.collect()
        torch.cuda.empty_cache()
    selection['selected']=max(order,key=lambda name:selection['variants'][name]['best']['validation']['mean_ccc'])
    dump(folder(n)/'selection.json',selection)
    del train,valid
    gc.collect()
    torch.cuda.empty_cache()
    test_models(n,selection)
    print('DONE',n,flush=True)

if __name__=='__main__':
    main(int(sys.argv[1]))

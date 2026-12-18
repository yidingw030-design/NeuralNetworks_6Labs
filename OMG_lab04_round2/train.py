"""Lab 04, second regularization experiment. No test pass."""
from setup_data import HERE,sha,hashes,dump
from common import mean_metric,regression_metrics,legacy_history
from pretrained_net import FaceRegressor,DIGEST
from image_processor import process,faces
from losses import objective
import torch, numpy as np, json,time,math,gc,sys
from pathlib import Path

ROOT=HERE.parent
O=HERE/'runs'
default=dict(seed=1234,batch_size=128,dropout=.5,frames_per_clip=12,
             aug=dict(degrees=7,min_crop=.85,contrast=.15,brightness=.08,erase=.2),
             patience=5,epochs=20,head_lr=.001,finetune_head_lr=.0003,layer4_lr=.00003,
             warmup=3,model='staged',loss='joint',weight_decay=.02)
runs={
 'frozen_joint':dict(default,model='frozen',epochs=12),
 'stage_joint_lowwd':dict(default,weight_decay=.0005),
 'stage_joint':dict(default),
 'stage_ccc':dict(default,loss='ccc'),
 'tiny_joint':dict(default,model='tiny',head_lr=.002,epochs=24)
}
protocol=dict(selection='maximum validation mean clip CCC, earliest epoch on ties',
    splits={s:hashes[s] for s in ('train','validation')},weights_sha256=DIGEST,variants=runs,
    objective='joint = (1-mean CCC) + 0.5 * mean squared error standardized by train clip SD',
    previous='OMG_retrain/Lab_04/transfer_ccc',torch=str(torch.__version__))
def preserve():
    base=ROOT/'OMG_retrain'/'Lab_04'
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(base.rglob('*'))
            if p.is_file() and p.suffix in ('.json','.npz','.csv')}
def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)

def metrics(ds,p):
    pooled=ds.pool(p)
    r=regression_metrics(ds.target,pooled)
    f=regression_metrics(ds.samples,p)
    return dict(mean_ccc=mean_metric(r,'ccc'),mean_mse=mean_metric(r,'mse'),
                sample_mse=mean_metric(f,'mse'),clips=r,samples=f)

def preds(path,ds,p):
    np.savez_compressed(path,clip_ids=ds.ids,counts=ds.counts,clip_target=ds.target,
                        clip_prediction=ds.pool(p),target=ds.samples,prediction=p)

@torch.no_grad()
def infer(model,ds,cfg,idx=None):
    model.eval()
    if idx is None:idx=np.arange(ds.num)
    outputs=[]
    for x,_,_ in ds.batches(idx,cfg,False):
        x=process(x.cuda(non_blocking=True),False,cfg['aug'])
        with torch.autocast('cuda'):
            outputs.append(model(x))
    p=torch.cat(outputs).cpu().numpy()
    assert np.isfinite(p).all() and p.shape==(len(idx),2)
    return p

def train_epoch(model,train,cfg,idx,opt,scaler):
    total=torch.zeros((),device='cuda')
    for x,t,_ in train.batches(idx,cfg,True):
        x=process(x.cuda(non_blocking=True),True,cfg['aug'])
        t=t.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            p=model(x)
        loss=objective(p,t,model.sigma,cfg['loss'])
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total+=loss.detach()*len(t)
    v=float(total)/len(idx)
    if not math.isfinite(v):raise ValueError('Non-finite objective')
    return v

def phase(cfg,epoch):
    if cfg['model']=='tiny':return 'tiny'
    if cfg['model']=='frozen' or epoch<=cfg['warmup']:return 'head'
    return 'layer4'

def set_lr(cfg,opt,epoch,stage):
    start=cfg['warmup'] if stage=='layer4' else 0
    factor=.1+.9*(1+math.cos(math.pi*(epoch-start-1)/max(1,cfg['epochs']-start-1)))/2
    if cfg['model']=='staged' and stage=='head':factor=1.
    head=(cfg['finetune_head_lr'] if stage=='layer4' else cfg['head_lr'])*factor
    body=cfg['layer4_lr']*factor if stage=='layer4' else (head if stage=='tiny' else 0.)
    opt.param_groups[0]['lr']=head
    opt.param_groups[1]['lr']=body
    return head,body

def fit(name,cfg,train,val):
    path=O/name
    path.mkdir(parents=True,exist_ok=True)
    seed=cfg['seed']
    torch.manual_seed(seed)
    mu=train.target.mean(0)
    sd=train.target.std(0)
    model=FaceRegressor(cfg,mu,sd).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW([{'params':model.head.parameters()},{'params':model.backbone.parameters()}],
                          lr=cfg['head_lr'],weight_decay=cfg['weight_decay'],fused=True)
    scaler=torch.amp.GradScaler('cuda')
    history=[]
    latest=path/'latest.pt'
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        assert state['config']==cfg and state['splits']==protocol['splits']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        history=state['history']
        if history and next(iter(history[0]['validation']['clips']))=='valence':
            history=legacy_history(history)
        del state
    probe=train.subset(6)
    def best():
        return max(history,key=lambda h:h['validation']['mean_ccc'])
    def stopped():
        # A staged run gets at least five epochs with layer4 unfrozen.
        last=cfg['warmup'] if cfg['model']=='staged' else 0
        return history and len(history)-max(last,best()['epoch'])>=cfg['patience']
    for epoch in range(len(history)+1,cfg['epochs']+1):
        if stopped():break
        tick=time.monotonic()
        torch.manual_seed(seed+epoch)
        rng=np.random.default_rng(seed+epoch)
        idx=rng.permutation(train.subset(cfg['frames_per_clip'],rng))
        stage=phase(cfg,epoch)
        model.set_stage(stage)
        rates=set_lr(cfg,opt,epoch,stage)
        loss=train_epoch(model,train,cfg,idx,opt,scaler)
        vp=infer(model,val,cfg)
        vm=metrics(val,vp)
        tp=infer(model,train,cfg,probe)
        pm=regression_metrics(train.samples[probe],tp)
        row=dict(epoch=epoch,stage=stage,lr=list(rates),n_train=len(idx),train_loss=loss,
                 params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 train_probe_mse=mean_metric(pm,'mse'),validation=vm,seconds=time.monotonic()-tick)
        history.append(row)
        state=dict(config=cfg,splits=protocol['splits'],epoch=epoch,model=model.state_dict())
        if best()['epoch']==epoch:
            save(path/'best.pt',state)
            preds(path/'validation.npz',val,vp)
        save(latest,dict(state,optimizer=opt.state_dict(),scaler=scaler.state_dict(),history=history))
        dump(path/'history.json',history)
        print('%s %d %s probeMSE %.5f valFrameMSE %.5f clipMSE %.5f CCC %.4f best %d %.1fs' %
              (name,epoch,stage,row['train_probe_mse'],vm['sample_mse'],vm['mean_mse'],vm['mean_ccc'],
               best()['epoch'],row['seconds']),flush=True)
    result=dict(epoch=best()['epoch'],epochs=len(history),validation=best()['validation'],
                total_params=sum(p.numel() for p in model.parameters()),
                best_sha256=sha(path/'best.pt'),early_stop=bool(stopped() and len(history)<cfg['epochs']))
    dump(path/'selected.json',result)
    return result

def init():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
def main():
    init()
    if (HERE/'protocol.json').exists() and '--new-run' not in sys.argv:
        assert json.loads((HERE/'protocol.json').read_text())==protocol
        assert json.loads((HERE/'preserved.json').read_text())==preserve()
    else:
        dump(HERE/'preserved.json',preserve())
        dump(HERE/'protocol.json',protocol)
    train,val=faces('train'),faces('validation')
    assert not set(train.ids)&set(val.ids)
    results={}
    for name,cfg in runs.items():
        results[name]=fit(name,cfg,train,val)
        torch.cuda.empty_cache()
        gc.collect()
    selected=max(results,key=lambda n:results[n]['validation']['mean_ccc'])
    dump(HERE/'selection.json',dict(selected=selected,results=results))
    print('SELECTED',selected,flush=True)
    for name,cfg in runs.items():
        path=O/name
        state=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        assert state['epoch']==results[name]['epoch'] and state['config']==cfg
        model=FaceRegressor(cfg,train.target.mean(0),train.target.std(0)).cuda().to(memory_format=torch.channels_last)
        model.load_state_dict(state['model'])
        p=infer(model,train,cfg)
        preds(path/'train.npz',train,p)
        m=metrics(train,p)
        r=results[name]
        r['train']=m
        for k in ['sample_mse','mean_mse','mean_ccc']:
            r[k+'_gap']=(r['validation'][k]-m[k])*(-1 if k=='mean_ccc' else 1)
        print('FULL',name,'frame MSE gap %.5f mean CCC gap %.4f' % (r['sample_mse_gap'],r['mean_ccc_gap']),flush=True)
        dump(path/'full.json',r)
        del model,state
    assert preserve()==json.loads((HERE/'preserved.json').read_text())
    dump(HERE/'metrics.json',dict(selected=selected,results=results))
    print('DONE',flush=True)
if __name__=='__main__':main()

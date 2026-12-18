"""Verify files, labels, training stages and split-level scores without using test predictions."""
from train import HERE,ROOT,O,preserve,protocol,runs,phase,sha,dump
import csv,json,sys
import numpy as np
import torch

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def scores(y,p):
    y,p=y.astype(np.float64),p.astype(np.float64)
    mse=((y-p)**2).mean(0)
    cov=((y-y.mean(0))*(p-p.mean(0))).mean(0)
    ccc=2*cov/(y.var(0)+p.var(0)+(y.mean(0)-p.mean(0))**2)
    return mse,ccc
def check(path,stats,manifest):
    with np.load(path) as d:
        keys=d['clip_ids'].tolist()
        counts=d['counts']
        y,p=d['clip_target'],d['clip_prediction']
        assert keys==[r['clip'] for r in manifest] and len(keys)==len(set(keys))
        assert np.array_equal(counts,[int(r['frames']) for r in manifest])
        np.testing.assert_allclose(y,[[float(r['arousal']),float(r['valence'])] for r in manifest],atol=2e-5)
        for arr,means in [('prediction',p),('target',y)]:
            v=d[arr]
            assert v.shape==(counts.sum(),2) and np.isfinite(v).all()
            np.testing.assert_allclose(np.add.reduceat(v.astype(float),counts.cumsum()-counts,axis=0)/counts[:,None],means,atol=3e-5)
        for unit,true,pred in [('samples',d['target'],d['prediction']),('clips',y,p)]:
            mse,ccc=scores(true,pred)
            for i,axis in enumerate(['arousal','valence']):
                assert stats[unit][axis]['n']==len(true)
                np.testing.assert_allclose([stats[unit][axis]['mse'],stats[unit][axis]['ccc']],[mse[i],ccc[i]],atol=1e-7)
            if unit=='samples':assert np.isclose(stats['sample_mse'],np.mean(mse))
            else:np.testing.assert_allclose([stats['mean_mse'],stats['mean_ccc']],[mse.mean(),ccc.mean()])
    return y,p
def main():
    current=read(HERE/'metrics.json')
    frozen=read(HERE/'selection.json')
    assert current['selected']==frozen['selected']==max(runs,key=lambda k:current['results'][k]['validation']['mean_ccc'])
    saved=read(HERE/'protocol.json')
    assert saved==dict(protocol,torch=saved['torch'])
    assert read(HERE/'preserved.json')==preserve()
    assert {p.stem for p in O.rglob('*.npz')}=={'train','validation'}
    assert set(protocol['splits'])=={'train','validation'}
    manifests={'train':[],'validation':[]}
    with (ROOT/'shared_datasets/OMG_holdout_v1/clips.csv').open(encoding='utf-8-sig') as source:
        for r in csv.DictReader(source):
            if r['split'] in manifests:manifests[r['split']].append(r)
    train_groups={r['group_prefix'] for r in manifests['train']}
    valid_groups=np.array([r['group_prefix'] for r in manifests['validation']])
    mask=~np.isin(valid_groups,list(train_groups))
    names=['previous']+list(runs)
    before=ROOT/'OMG_retrain'/'Lab_04'
    old=read(before/'generalization.json')['transfer_ccc']
    head=before/'transfer_ccc'
    oldspec=read(head/'spec.json')
    assert all(oldspec['split_sha256'][s]==h for s,h in protocol['splits'].items())
    rows=[]
    predictions={}
    for name in names:
        if name=='previous':
            row=old
            y,p=check(head/'validation.npz',row['validation'],manifests['validation'])
        else:
            row=current['results'][name]
            path=O/name
            assert row==read(path/'full.json')
            assert row['validation']==frozen['results'][name]['validation']
            if '--models' in sys.argv: assert sha(path/'best.pt')==row['best_sha256']
            h=read(path/'history.json')
            cfg=runs[name]
            assert row['epoch']==max(h,key=lambda r:r['validation']['mean_ccc'])['epoch']
            assert row['validation']==h[row['epoch']-1]['validation']
            assert len(h)==row['epochs'] and (len(h)==cfg['epochs'] or len(h)-row['epoch']>=cfg['patience'])
            for i,r in enumerate(h,1):
                assert r['epoch']==i and r['stage']==phase(cfg,i)
                assert r['n_train']==20832 and np.isfinite(r['train_loss'])
            ty,tp=check(path/'train.npz',row['train'],manifests['train'])
            if '--models' in sys.argv:
                model=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
                assert model['epoch']==row['epoch'] and model['config']==cfg and model['splits']==protocol['splits']
                if cfg['model']!='tiny' and (ROOT/'shared_models/resnet18-f37072fd.pth').is_file():
                    weights=torch.load(ROOT/'shared_models/resnet18-f37072fd.pth',map_location='cpu',weights_only=True)
                    for key,value in weights.items():
                        if key.startswith('fc.') or (key.startswith('layer4.') and phase(cfg,row['epoch'])=='layer4'):continue
                        assert torch.equal(value,model['model']['backbone.'+key]),key
                assert np.allclose(model['model']['mu'].numpy(),ty.mean(0)) and np.allclose(model['model']['sigma'].numpy(),ty.std(0))
            y,p=check(path/'validation.npz',row['validation'],manifests['validation'])
        predictions[name]=p
        t,v=row['train'],row['validation']
        rows.append(dict(model=name,epoch=row['epoch'],train_frame_mse=t['sample_mse'],
            val_frame_mse=v['sample_mse'],frame_gap=v['sample_mse']-t['sample_mse'],
            train_clip_mse=t['mean_mse'],val_clip_mse=v['mean_mse'],train_clip_ccc=t['mean_ccc'],
            val_clip_ccc=v['mean_ccc'],ccc_gap=t['mean_ccc']-v['mean_ccc'],
            valence_ccc=v['clips']['valence']['ccc'],arousal_ccc=v['clips']['arousal']['ccc'],
            validation_unshared_prefix_ccc=float(scores(y[mask],p[mask])[1].mean())))
    if '--check' in sys.argv:
        with (HERE/'comparison.csv').open(encoding='utf-8-sig') as f:
            saved=list(csv.DictReader(f))
        assert len(saved)==len(rows)
        for a,b in zip(saved,rows):
            assert a['model']==b['model']
            for key in b.keys()-{'model'}: assert np.isclose(float(a[key]),b[key])
        print('Verified all five second-round models and the reference model.')
        return
    with (HERE/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    # Exploratory validation uncertainty, no use for further training or model selection.
    keys,inv=np.unique(valid_groups,return_inverse=True)
    rng=np.random.default_rng(1234)
    g=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=5000)
    wt=g[:,inv]/g[:,inv].sum(1,keepdims=True)
    def resample(p):
        pred=p.astype(float)
        target=y.astype(float)
        cov=wt@(target*pred)-(wt@target)*(wt@pred)
        return (2*cov/(wt@(target**2+pred**2)-2*(wt@target)*(wt@pred))).mean(1)
    delta=resample(predictions[current['selected']])-resample(predictions['previous'])
    report=dict(previous_files_unchanged=len(preserve()),best_new=current['selected'],train_clips=len(ty),
                validation_clips=len(y),validation_groups=len(keys),validation_unshared_clips=int(mask.sum()),
                unshared_prefixes=len(set(valid_groups[mask])),validation_mean_ccc_delta_interval=np.quantile(delta,[.025,.975]).tolist(),
                note='Descriptive resampling of validation groups only. Does not account for validation selection or variance over training seeds.',
                rows=rows)
    dump(HERE/'verified.json',report)
    for r in rows:
        print(r['model'],r['epoch'],*(round(r[k],5) for k in ('val_clip_ccc','val_clip_mse','frame_gap','validation_unshared_prefix_ccc')))
    print('verified',report['best_new'],report['validation_mean_ccc_delta_interval'])
if __name__=='__main__':main()

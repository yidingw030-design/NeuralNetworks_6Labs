"""Recompute clip scores from saved predictions against the holdout manifest."""
from common import *
import csv
from sklearn.metrics import f1_score,accuracy_score
with (OUT/'clips.csv').open(encoding='utf-8-sig') as f:
    manifest=list(csv.DictReader(f))
parts={s:[r for r in manifest if r['split']==s] for s in hashes}
for split,path in LISTS.items():
    if path.is_file(): assert sha(path)==hashes[split],path
assert all(len(parts[s])==audit['splits'][s]['clips'] for s in hashes)
assert len({r['clip'] for r in manifest})==2180
assert not ({r['group_prefix'] for r in parts['test']} & {r['group_prefix'] for r in manifest if r['split']!='test'})
def targets(split):
    return np.array([[float(r['arousal']),float(r['valence'])] for r in parts[split]])
def check_npz(file,split,row,kind):
    with np.load(file) as d:
        ids=d['clip_ids'].tolist()
        assert ids==[r['clip'] for r in parts[split]] and len(ids)==len(set(ids)),file
        if kind=='classifier':
            y=np.array([int(r['label']) for r in parts[split]])
            p=d['clip_prediction']
            assert np.array_equal(y,d['clip_target']) and np.isin(p,np.arange(7)).all()
            assert np.isclose(f1_score(y,p,labels=np.arange(7),average='macro'),row['clips']['macro_f1'])
            assert np.isclose(accuracy_score(y,p),row['clips']['accuracy'])
            fy,fp=d['frame_target'],d['frame_prediction']
            assert len(fy)==audit['splits'][split]['frames']
            assert np.isclose(f1_score(fy,fp,labels=np.arange(7),average='macro'),row['frames']['macro_f1'])
            return
        if kind=='deep':
            y,p=d['clip_target'],d['clip_prediction']
            counts=d['counts']
            assert sum(counts)==len(d['prediction'])
            pool=np.add.reduceat(d['prediction'],counts.cumsum()-counts,axis=0)/counts[:,None]
            np.testing.assert_allclose(p,pool)
            stats=row['clips']
        else:
            y,p=d['target'],d['prediction']
            stats=row['regression']
        assert np.allclose(y,targets(split),atol=2e-5) and np.isfinite(p).all()
        for axis,label in enumerate(('arousal','valence')):
            a,b=y[:,axis].astype(float),p[:,axis].astype(float)
            ccc=2*np.mean((a-a.mean())*(b-b.mean()))/(a.var()+b.var()+(a.mean()-b.mean())**2)
            assert np.isclose(ccc,stats[label]['ccc']) and np.isclose(((a-b)**2).mean(),stats[label]['mse'])

def audit_lab(n):
    out=folder(n)
    data=json.loads((out/'metrics.json').read_text())
    prior=json.loads((out/'selection.json').read_text())
    result=[]
    def reg(name,split,metrics,selected,epoch=None):
        v,a=(metrics[k] for k in ('valence','arousal'))
        result.append(dict(lab=n,model=name,split=split,selected=selected,epoch=epoch,
            valence_ccc=v['ccc'],arousal_ccc=a['ccc'],mean_ccc=(a['ccc']+v['ccc'])/2,
            valence_mse=v['mse'],arousal_mse=a['mse'],mean_mse=(a['mse']+v['mse'])/2))
    if n<=3:
        assert data['split_sha256']==hashes and prior['validation']==data['validation'] and not prior['test']
        assert len(data['test'])==len(data['validation'])=={2:6,3:4}[n]
        for split in ('validation','test'):
            for name,row in data[split].items():
                if '--models' in sys.argv:
                    assert (out/(name+'.joblib')).is_file() or (ROOT/'models'/'omg'/out.name/(name+'.npz')).is_file()
                kind='regressor' if 'regression' in row else 'classifier'
                check_npz(out/(name+'_'+split+'.npz'),split,row,kind)
                selected=data['selected_'+kind]==name
                if kind=='regressor':
                    reg(name,split,row['regression'],selected)
                else:
                    result.append(dict(lab=n,model=name,split=split,selected=selected,
                        clip_macro_f1=row['clips']['macro_f1'],clip_accuracy=row['clips']['accuracy'],
                        frame_macro_f1=row['frames']['macro_f1']))
    else:
        assert data['selected']==prior['selected']==max(prior['variants'],key=lambda k:prior['variants'][k]['best']['validation']['mean_ccc'])
        assert len(data['variants'])=={4:4,5:2,6:1}[n]
        for name,r in data['variants'].items():
            assert r['split_sha256']==hashes and 'test' not in prior['variants'][name]
            if '--models' in sys.argv: assert (out/name/'best.pt').is_file()
            h=json.loads((out/name/'history.json').read_text())
            assert r['best']==prior['variants'][name]['best']==max(h,key=lambda e:e['validation']['mean_ccc'])
            assert [v['epoch'] for v in h]==list(range(1,len(h)+1))
            assert len(h)==r['config']['epochs'] or len(h)-r['best']['epoch']==r['config']['patience']
            for split in ('validation','test'):
                row=r['best']['validation'] if split=='validation' else r['test']
                check_npz(out/name/(split+'.npz'),split,row,'deep')
                reg(name,split,row['clips'],name==data['selected'],r['best']['epoch'])
    print('Verified',n,len(result),'rows',flush=True)
    return result

def summarize():
    rows=[]
    for n in range(2,7):
        rows.extend(audit_lab(n))
    if '--check' in sys.argv:
        with (BASE/'scores.csv').open(encoding='utf-8-sig') as f:
            saved=list(csv.DictReader(f))
        assert len(saved)==len(rows)
        for old,new in zip(saved,rows):
            for k,v in new.items():
                if isinstance(v,float): assert np.isclose(float(old[k]),v), (old,k)
                else: assert old[k]==('' if v is None else str(v)),(old,k)
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (BASE/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    baseline={}
    for s in ('validation','test'):
        y=targets(s)
        mse=((y-targets('train').mean(0))**2).mean(0)
        baseline[s]=dict(valence_mse=mse[1],arousal_mse=mse[0],mean_mse=float(mse.mean()))
    dump(BASE/'verified.json',dict(mean_baseline=baseline,verified_rows=len(rows),split_sha256=hashes,
          selected=[r for r in rows if r['selected']]))
    print('All checks passed.')
if __name__=='__main__':
    if [x for x in sys.argv[1:] if x not in ("--models","--check")]:
        for num in sys.argv[1:]:
            if num not in ("--check","--models"): audit_lab(int(num))
    else:summarize()

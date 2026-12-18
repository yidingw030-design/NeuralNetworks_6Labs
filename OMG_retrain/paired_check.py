"""Resample whole test prefixes, keeping the competing model predictions paired."""
from common import *
import csv

def compare():
    out=folder(4)
    info=json.loads((out/'selection.json').read_text())['variants']
    groups={}
    with (OUT/'clips.csv').open(encoding='utf-8-sig') as source:
        groups={r['clip']:r['group_prefix'] for r in csv.DictReader(source) if r['split']=='test'}
    observed={}
    predictions={}
    for name in info:
        with np.load(out/name/'test.npz') as d:
            if not predictions:
                ids=list(d['clip_ids'])
                y=d['clip_target'].astype(float)
            assert ids==list(d['clip_ids']) and np.array_equal(y,d['clip_target'])
            predictions[name]=d['clip_prediction'].astype(float)
    keys,inv=np.unique([groups[k] for k in ids],return_inverse=True)
    assert len(keys)==17
    rng=np.random.default_rng(1234)
    reps=5000
    counts=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=reps)
    weights=np.vstack((np.ones(len(ids)),counts[:,inv])).astype(float)
    weights/=weights.sum(axis=1,keepdims=True)
    def metrics(p):
        mse=weights@((p-y)**2)
        cov=weights@(y*p)-(weights@y)*(weights@p)
        ccc=2*cov/(weights@(y**2+p**2)-2*(weights@y)*(weights@p))
        return {'mean_ccc':ccc.mean(1),'mean_mse':mse.mean(1)}
    for name,pred in predictions.items():
        observed[name]=metrics(pred)
    def diff(a,b):
        values={}
        for key in ('mean_ccc','mean_mse'):
            delta=observed[a][key]-observed[b][key]
            values[key]=dict(delta=float(delta[0]),interval95=np.quantile(delta[1:],[.025,.975]).tolist())
        return dict(a=a,b=b,a_minus_b=values)
    score=lambda name:info[name]['best']['validation']['mean_ccc']
    baseline=max(['mse','ccc'],key=score)
    tuned=max(['transfer_mse','transfer_ccc'],key=score)
    report=dict(prefixes=len(keys),replicates=reps,seed=1234,
                interpretation='Paired percentile intervals conditional on fitted weights and observed test prefixes. Training seed uncertainty excluded.',
                selected=diff(tuned,baseline),by_loss={k:diff('transfer_'+k,k) for k in ('mse','ccc')})
    dump(out/'paired_test.json',report)
    print(report['selected'])
if __name__=='__main__':compare()

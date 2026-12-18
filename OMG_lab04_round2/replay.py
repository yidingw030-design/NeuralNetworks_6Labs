"""Reload each selected model and independently replay the full validation split."""
from train import HERE,O,faces,FaceRegressor,runs,init,metrics,infer,torch,np,dump,sha,protocol
import json
def main():
    init()
    val=faces('validation')
    results=json.loads((HERE/'metrics.json').read_text())['results']
    checks={}
    for name,cfg in runs.items():
        path=O/name
        assert sha(path/'best.pt')==results[name]['best_sha256']
        pack=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        assert pack['splits']==protocol['splits'] and pack['config']==cfg
        model=FaceRegressor(cfg,np.zeros(2),np.ones(2),init_weights=False)
        model.load_state_dict(pack['model'])
        model.cuda().to(memory_format=torch.channels_last)
        p=infer(model,val,cfg)
        with np.load(path/'validation.npz') as saved:
            assert np.array_equal(val.ids,saved['clip_ids'])
            maxchange=float(np.max(np.abs(p-saved['prediction'])))
        m=metrics(val,p)
        delta=abs(m['mean_ccc']-results[name]['validation']['mean_ccc'])
        checks[name]=dict(frames=len(p),max_abs_difference=maxchange,mean_ccc_difference=delta)
        print(name,checks[name],flush=True)
        assert delta<1.e-4 and maxchange<.01
    dump(HERE/'replay.json',checks)
if __name__=='__main__':main()

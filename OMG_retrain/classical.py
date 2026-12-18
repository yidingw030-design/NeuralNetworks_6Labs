from common import *
from Lab_02.code import main as face
from Lab_03.code import main as audio
from course_data import LABELS,NAMES
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
import joblib, warnings
from time import perf_counter

def score(clips,proba,classes,path,lab):
    frame_y=np.concatenate([c.labels for c in clips])
    counts=np.array([len(c.labels) for c in clips])
    clip_y=np.array([c.label for c in clips])
    if lab==2:
        fp,cp,pooled=face.summarize_predictions(clips,proba,classes)
    else:
        cp=pooled=classes[proba.argmax(1)]
        fp=np.repeat(cp,counts)
    np.savez_compressed(path,clip_ids=[c.name for c in clips],frame_counts=counts,
        frame_target=frame_y,frame_prediction=fp,clip_target=clip_y,clip_prediction=cp,clip_mean_probability=pooled)
    def metrics(y,p):
        return classification_metrics(y,p,LABELS['omg'],NAMES['omg'])
    return dict(frames=metrics(frame_y,fp),clips=metrics(clip_y,cp),clips_mean_probability=metrics(clip_y,pooled))

def extract(n,family,clips,split,out):
    if n==2:
        return face.calc_features(clips,family)
    return audio.calc_features(clips,family,out/f'{split}_{family}_features.npz')

def run(n):
    out=folder(n)
    cfg=config(n)
    families=['distance','geometry','motion'] if n==2 else cfg['smile_feature_sets']
    train=load('train')
    valid=load('validation')
    y=np.concatenate([c.labels for c in train]) if n==2 else np.array([c.label for c in train])
    result={'config':cfg,'split_sha256':hashes,'validation':{},'test':{}}
    for family in families:
        x=extract(n,family,train,'train',out)
        v=extract(n,family,valid,'validation',out)
        methods=['logistic','logistic_pca','extra_trees'] if family=='geometry' else ['logistic']
        for method in methods:
            name=family+'_'+method
            print('Fitting',name,x.shape,flush=True)
            start=perf_counter()
            with warnings.catch_warnings(record=True) as log:
                warnings.simplefilter('always')
                if n==2:
                    model,proba=face.classification(x,y,v,train,method,cfg)
                else:
                    model,_=audio.classification(x,y,v,cfg)
                    proba=model.predict_proba(v)
            joblib.dump(model,out/(name+'.joblib'),compress=2)
            row=score(valid,proba,model.classes_,out/(name+'_validation.npz'),n)
            row.update(family=family,seconds=perf_counter()-start,warnings=[str(w.message) for w in log])
            result['validation'][name]=row
            print(name,'validation clip macro F1',row['clips']['macro_f1'],'warnings',len(log),flush=True)
            dump(out/'progress.json',result)
            del model
        if family=='geometry' or n==3:
            name=family+'_ridge'
            model=make_pipeline(*([SimpleImputer(strategy='median')] if n==3 else []),
                                StandardScaler(),Ridge(alpha=cfg['ridge_alpha']))
            targets=np.concatenate([c.targets for c in train]) if n==2 else np.stack([c.target for c in train])
            model.fit(x,targets)
            joblib.dump(model,out/(name+'.joblib'),compress=2)
            pred=model.predict(v)
            if n==2:
                pred=face.summarize_regression(valid,pred)
            result['validation'][name]={'family':family,'regression':regression(valid,pred,out/(name+'_validation.npz'))}
        del x,v
    del train,valid
    dump(out/'progress.json',result)
    evaluate(n,result)

def evaluate(n,result):
    out=folder(n)
    assert result['config']==config(n) and result['split_sha256']==hashes
    families=['distance','geometry','motion'] if n==2 else config(n)['smile_feature_sets']
    rows=result['validation']
    assert len(rows)=={2:6,3:4}[n]
    result['selected_classifier']=max((k for k in rows if 'clips' in rows[k]),key=lambda k:rows[k]['clips']['macro_f1'])
    result['selected_regressor']=max((k for k in rows if 'regression' in rows[k]),key=lambda k:mean_metric(rows[k]['regression'],'ccc'))
    dump(out/'selection.json',result)
    test=load('test')
    for family in families:
        x=extract(n,family,test,'test',out)
        for name,row in rows.items():
            if row['family']!=family: continue
            model=joblib.load(out/(name+'.joblib'))
            if 'clips' in row:
                record=score(test,model.predict_proba(x),model.classes_,out/(name+'_test.npz'),n)
                print(name,'test clip macro F1',record['clips']['macro_f1'],flush=True)
            else:
                pred=model.predict(x)
                if n==2: pred=face.summarize_regression(test,pred)
                record={'regression':regression(test,pred,out/(name+'_test.npz'))}
            result['test'][name]=record
            del model
    dump(out/'metrics.json',result)
    print('DONE',n,flush=True)

if __name__=='__main__':
    n=int(sys.argv[1])
    if '--resume-eval' in sys.argv:
        result=json.loads((folder(n)/'progress.json').read_text())
        for f in (['geometry'] if n==2 else config(n)['smile_feature_sets']):
            name=f+'_ridge'
            with np.load(folder(n)/(name+'_validation.npz')) as d:
                result['validation'][name]=dict(family=f,regression=regression_metrics(d['target'],d['prediction']))
        evaluate(n,result)
    else:
        run(n)

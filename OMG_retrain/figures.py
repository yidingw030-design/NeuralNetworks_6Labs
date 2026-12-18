from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'tools'))
from evaluation import plot_confusion,plot_regression
def read(p):return json.loads(p.read_text(encoding='utf8'))
def history(src,path,title):
    h=read(src/'history.json')
    e=[i['epoch'] for i in h]
    best=max(h,key=lambda i:i['validation']['mean_ccc'])['epoch']
    f,ax=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
    if n==4:
        ax[0].plot(e,[np.mean([i['train_probe'][k]['mse'] for k in ('arousal','valence')]) for i in h],label='Выборка из обучения')
    else:ax[0].plot(e,[i['train_loss'] for i in h],label='Обучение')
    ax[0].plot(e,[i['validation']['sample_mse'] for i in h],label='Валидация')
    ax[0].set_ylabel('MSE')
    for k,l in [('arousal','Активация'),('valence','Валентность')]:
        ax[1].plot(e,[i['validation']['clips'][k]['ccc'] for i in h],label=l)
    ax[1].set_ylabel('CCC по клипам')
    for a in ax:
        a.axvline(best,color='#444',lw=1,ls='--',label=f'Эпоха {best}')
        a.set_xlabel('Эпоха')
        a.set_xticks([1]+list(range(5,len(e)+1,5)))
        a.grid(alpha=.24);a.legend(fontsize=8)
    f.suptitle(title,fontsize=12)
    f.savefig(path,dpi=190);plt.close(f)
for n in range(2,7):
    lab=f'Lab_0{n}'
    src=R/'OMG_retrain'/lab
    d=read(src/'metrics.json')
    out=R/lab/'report'/'assets'
    out.mkdir(parents=True,exist_ok=True)
    if n<=3:
        name=d['selected_classifier']
        short='Extra Trees' if n==2 else 'eGeMAPSv02'
        for lv,title in [('clips','клипы'),('frames','кадры')]:
            plot_confusion(out/f'omg_{name.removesuffix("_logistic")}_{lv}.png',f'OMG, локальный тест — {short}, {title}',d['test'][name][lv],['anger','disgust','fear','happy','neutral','sad','surprise'])
        for name in d['test']:
            if name.endswith('ridge'):
                data=np.load(src/f'{name}_test.npz')
                title={'geometry_ridge':'Геометрия','eGeMAPSv02_ridge':'eGeMAPSv02','ComParE_2016_ridge':'ComParE 2016'}[name]
                plot_regression(out/('omg_regression.png' if n==2 else 'omg_'+name.replace('_ridge','_regression.png')),data['target'],data['prediction'],'OMG, локальный тест — '+title)
    else:
        labels={4:[('transfer_mse','ResNet-18, перенос весов, MSE'),('transfer_ccc','ResNet-18, перенос весов, CCC')],
                5:[('step1','3D-CNN, шаг 1'),('step4','3D-CNN, шаг 4')],6:[('statistics_pooling','CNN со статистическим пулингом')]}[n]
        for name,title in labels:
            history(src/name,out/(name.removeprefix('transfer_')+'_training.png'),title)
            z=np.load(src/name/'test.npz')
            plot_regression(out/(name.removeprefix('transfer_')+'_predictions.png'),z['clip_target'],z['clip_prediction'],'Локальный тест — '+title)
    print(n,len(list(out.glob('*.png'))))

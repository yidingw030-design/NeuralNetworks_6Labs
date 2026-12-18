"""Measure generalization gaps for the saved Lab 4 models, in evaluation mode."""
from common import *
import csv
from deep import Data,build,evaluate,torch
out=folder(4)
def full_training_scores():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    scores=json.loads((out/'metrics.json').read_text())
    train=Data('train',4)
    report={}
    for name,item in scores['variants'].items():
        cfg=item['config']
        model=build(4,cfg)
        path=out/name/'best.pt'
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        assert checkpoint['epoch']==item['best']['epoch'] and checkpoint['spec']['split_sha256']==hashes
        model.load_state_dict(checkpoint['model'])
        stats,_,_=evaluate(model,train,cfg)
        valid=item['best']['validation']
        report[name]={'epoch':item['best']['epoch'],'sha256':sha(path),'train':stats,
                      'validation':valid,'test':item['test'],
                      'clip_mse_gap':valid['mean_mse']-stats['mean_mse'],
                      'clip_ccc_gap':stats['mean_ccc']-valid['mean_ccc'],
                      'frame_mse_gap':valid['sample_mse']-stats['sample_mse']}
        print(name,'epoch',report[name]['epoch'],'frame MSE gap',report[name]['frame_mse_gap'],
              'clip MSE gap',report[name]['clip_mse_gap'],flush=True)
        del model,checkpoint
    dump(out/'generalization.json',report)


def export_epochs():
    fields = ['variant','epoch','training_objective','train_probe_frame_mse',
              'validation_frame_mse','validation_clip_mse','validation_clip_ccc','chosen']
    with (out/'epochs.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for name in ('mse','transfer_mse','ccc','transfer_ccc'):
            records = json.loads((out/name/'history.json').read_text())
            best = max(records,key=lambda entry: entry['validation']['mean_ccc'])
            for record in records:
                val = record['validation']
                writer.writerow([name,record['epoch'],record['train_loss'],
                                 mean_metric(record['train_probe'],'mse'),val['sample_mse'],
                                 val['mean_mse'],val['mean_ccc'],record is best])

if __name__ == '__main__':
    export_epochs()
    if '--epochs-only' not in sys.argv:
        full_training_scores()

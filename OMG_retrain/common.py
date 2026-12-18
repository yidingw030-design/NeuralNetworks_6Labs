import os, sys, hashlib, json
from pathlib import Path
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT)]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT / '.cache' / 'matplotlib'))
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS']='4'
os.environ['NUMBA_CACHE_DIR']=str(BASE/'cache'/'numba')
import numpy as np
from omg_holdout import LISTS, OUT, read_split, sha, prefix
from evaluation import regression_metrics, classification_metrics
audit = json.loads((OUT/'audit.json').read_text())
hashes = {s:details['list_sha256'] for s,details in audit['splits'].items()}
def load(split):
    if sha(LISTS[split])!=hashes[split]:
        raise RuntimeError('Split changed: '+split)
    clips=read_split(split)
    info=audit['splits'][split]
    assert len(clips)==info['clips'] and sum(len(c.frames) for c in clips)==info['frames']
    return clips
def config(n):
    return json.loads((ROOT/f'Lab_{n:02d}'/'configs'/'experiment.json').read_text())
def folder(n):
    p=BASE/f'Lab_{n:02d}'
    p.mkdir(exist_ok=True)
    return p
def dump(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def mean_metric(metrics,key):
    return float(np.mean([metrics[x][key] for x in ('valence','arousal')]))
def regression(clips, pred, out):
    y=np.stack([c.target for c in clips])
    assert pred.shape==y.shape and np.isfinite(pred).all()
    np.savez_compressed(out,clip_ids=[c.name for c in clips],target=y,prediction=pred)
    return regression_metrics(y,pred)

def save_checkpoint(path,state):
    import torch
    temporary=path.with_suffix('.partial')
    torch.save(state,temporary)
    temporary.replace(path)


def legacy_history(obj):
    """Normalize the old metric keys in a resumed checkpoint, leaving arrays unchanged."""
    if isinstance(obj, list):
        return [legacy_history(x) for x in obj]
    if isinstance(obj, dict):
        keys = {'valence': 'arousal', 'arousal': 'valence'}
        return {keys.get(k, k): legacy_history(v) for k, v in obj.items()}
    return obj

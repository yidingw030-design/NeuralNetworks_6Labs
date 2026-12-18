from common import *
from cache_faces import location,prepare
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import torch
from torch.nn import functional as F
from av_batches import EmotionSamples

class Data:
    def __init__(self,split,n):
        self.n=n
        self.split=split
        cfg=config(n)
        self.clips=c=load(split)
        self.ids=[k.name for k in c]
        self.target=np.stack([k.target for k in c])
        self.raw_counts=np.array([len(k.frames) for k in c])
        self.starts=np.cumsum(self.raw_counts)-self.raw_counts
        if n==6:
            from Lab_06.code.audio_processor import LogMel
            cfg.pop('variants')
            audio=lru_cache(maxsize=None)(LogMel(BASE/'cache'/'audio',cfg))
            self.sounds=EmotionSamples(c,cfg,None,audio)
            self.counts=np.ones(len(c),dtype=int)
            self.samples=self.target
        else:
            size=cfg['image_size']
            prepare(split,size)
            self.frames=np.load(location(split,size),mmap_mode='r')
            assert self.frames.shape==(self.raw_counts.sum(),size,size,3)
            stride=cfg.get('anchor_stride',1)
            self.counts=(self.raw_counts+stride-1)//stride
            self.groups=np.repeat(np.arange(len(c)),self.counts)
            if n==4:
                self.samples=np.concatenate([k.targets for k in c])
            else:
                self.anchors=np.concatenate([np.arange(0,count,stride) for count in self.raw_counts])
                self.samples=self.target[self.groups]
        self.num=len(self.samples)
        print('Loaded',split,n,self.num,flush=True)
    def pool(self,p):
        return np.add.reduceat(p,self.counts.cumsum()-self.counts,axis=0)/self.counts[:,None]
    def subset(self,k,rng=None):
        # One frame in each of k approximately equal intervals within each clip.
        count=np.minimum(k,self.raw_counts)
        off=np.concatenate([np.arange(j) for j in count])
        pos=off+(.5 if rng is None else rng.random(len(off)))
        return np.repeat(self.starts,count)+(pos*np.repeat(self.raw_counts/count,count)).astype(int)
    def get(self,idx,cfg):
        if self.n==5:
            clip=self.groups[idx]
            delta=(np.arange(cfg['depth'])-(cfg['depth']-1)//2)*cfg['temporal_step']
            frames=self.starts[clip,None]+np.clip(self.anchors[idx,None]+delta,0,self.raw_counts[clip,None]-1)
        else:
            frames=idx
        x=torch.from_numpy(self.frames[frames])
        return x.pin_memory(),torch.from_numpy(self.samples[idx]).pin_memory(),[]
    def batches(self,order,cfg,training):
        b=cfg['batch_size']
        if self.n==6:
            yield from self.sounds.batches(order,b,cfg['decode_workers'],False)
            return
        with ThreadPoolExecutor(3) as pool:
            todo=[]
            for i in range(0,len(order),b):
                todo.append(pool.submit(self.get,order[i:i+b],cfg))
                if len(todo)>=5: yield todo.pop(0).result()
            for item in todo: yield item.result()

def inputs(x,train,cfg):
    if x.dtype!=torch.uint8: return x
    if train:
        flips=torch.rand((len(x),)+(1,)*(x.ndim-1),device='cuda')<.5
        x=torch.where(flips,x.flip(-2),x)
    x=x.movedim(-1,1).float()
    if not cfg.get('transfer'):
        return x.mul_(1/127.5).sub_(1).contiguous()
    x.mul_(1/255)
    if train:
        # Small rotations, brightness and contrast changes on training images only.
        a,b,c=torch.rand((3,len(x)),device='cuda')*2-1
        angle=a*(7*np.pi/180)
        z=torch.zeros_like(a)
        matrix=torch.stack((angle.cos(),-angle.sin(),z,angle.sin(),angle.cos(),z),1).view(-1,2,3)
        grid=F.affine_grid(matrix,x.size(),align_corners=False)
        x=F.grid_sample(x,grid,padding_mode='reflection',align_corners=False)
        x=(x-.5)*(1+.15*b[:,None,None,None])+.5+.08*c[:,None,None,None]
        x=x.clamp_(0,1).contiguous(memory_format=torch.channels_last)
    mean,std=norm(x.device)
    return (x-mean)/std

@lru_cache(None)
def norm(device="cuda"):
    return tuple(torch.tensor(v,device=device).view(1,3,1,1) for v in
                 ((.485,.456,.406),(.229,.224,.225)))

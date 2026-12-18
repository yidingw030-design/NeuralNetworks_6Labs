from common import *
from concurrent.futures import ThreadPoolExecutor
from Lab_04.code.image_processor import face_image
from time import perf_counter
CACHE=ROOT/'.cache'/'omg_faces_v1'
def location(s,size):
    return CACHE/f'{s}_{hashes[s][:12]}_{size}.npy'
def prepare(split,size):
    path=location(split,size)
    CACHE.mkdir(parents=True,exist_ok=True)
    if path.is_file(): return
    clips=load(split)
    t=perf_counter()
    total=sum(len(c.frames) for c in clips)
    tmp=path.with_suffix('.part')
    data=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(total,size,size,3))
    offsets=np.cumsum([0]+[len(c.frames) for c in clips])
    def work(i):
        c=clips[i]
        for j,(image,points) in enumerate(zip(c.frames,c.landmarks)):
            data[offsets[i]+j]=face_image(image,points,size,False).transpose(1,2,0)
    with ThreadPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(work,range(len(clips)))):
            if i%200==0:print(split,size,i,len(clips),round(perf_counter()-t,2),flush=True)
    data.flush()
    del data
    tmp.replace(path)
    print('ready',split,size,total,flush=True)
if __name__=='__main__':
    for size in (128,96):
        for s in ('validation','train'):
            prepare(s,size)

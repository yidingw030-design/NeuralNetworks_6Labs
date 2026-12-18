"""Use the same 68-landmark crop as round one, with online training-only augmentation."""
from setup_data import cache_faces
from data import Data,norm
import torch
import torch.nn.functional as F

def faces(split):
    if split not in ('train','validation'):
        raise ValueError('This round only admits training and validation.')
    # cache_faces.prepare decodes RGB and crops each frame with Lab_04.code.image_processor.
    return Data(split,4)

def process(raw,training,aug):
    x=raw.movedim(-1,1).float().mul_(1/255.)
    if training:
        n,_,h,w=x.shape
        a,s,tx,ty,flip,contrast,brightness,erase,x0,y0,rw,rh=torch.rand((12,n),device=x.device)
        angle=(a*2-1)*(aug['degrees']*torch.pi/180)
        scale=1-s*(1-aug['min_crop'])
        shift=1-scale
        flip=torch.where(flip<.5,-1.,1.)
        c=angle.cos()*scale
        d=angle.sin()*scale
        theta=torch.stack([flip*c,-d,shift*(tx*2-1),flip*d,c,shift*(ty*2-1)],1).view(-1,2,3)
        grid=F.affine_grid(theta,x.shape,align_corners=False)
        x=F.grid_sample(x,grid,padding_mode='reflection',align_corners=False)
        x=((x-.5)*(1+aug['contrast']*(contrast[:,None,None,None]*2-1))+
           .5+aug['brightness']*(brightness[:,None,None,None]*2-1)).clamp_(0,1)
    mu,sigma=norm()
    x=(x-mu)/sigma
    if training:
        # Small rectangles filled with the normalization mean.
        xx=torch.arange(w,device=x.device)[None,:]/w
        yy=torch.arange(h,device=x.device)[None,:]/h
        mask_x=(xx-x0[:,None]).abs() < (.05+.065*rw)[:,None]
        mask_y=(yy-y0[:,None]).abs() < (.05+.065*rh)[:,None]
        mask=mask_y[:,:,None]&mask_x[:,None,:]&(erase<aug['erase'])[:,None,None]
        x.masked_fill_(mask[:,None],0)
    return x.contiguous(memory_format=torch.channels_last)

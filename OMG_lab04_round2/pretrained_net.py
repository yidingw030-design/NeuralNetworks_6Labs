from setup_data import HERE,sha
from torch import nn
import torch
from torchvision.models import resnet18

WEIGHTS=HERE.parent/'shared_models'/'resnet18-f37072fd.pth'
DIGEST='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'

def small_net():
    seq=[]
    channels=3
    for width in [24,40,72,112,160]:
        seq.extend([nn.Conv2d(channels,width,3,2,1,bias=False),nn.BatchNorm2d(width),nn.SiLU(),
                    nn.Conv2d(width,width,3,1,1,groups=width,bias=False),nn.BatchNorm2d(width),nn.SiLU()])
        channels=width
    return nn.Sequential(*seq,nn.AdaptiveAvgPool2d(1),nn.Flatten()),channels

class FaceRegressor(nn.Module):
    def __init__(self,cfg,mu,sigma,init_weights=True):
        super().__init__()
        self.tiny=cfg['model']=='tiny'
        if self.tiny:
            self.backbone,width=small_net()
        else:
            self.backbone=resnet18(weights=None)
            if init_weights:
                assert sha(WEIGHTS)==DIGEST
                self.backbone.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
            width=self.backbone.fc.in_features
            self.backbone.fc=nn.Identity()
            self.backbone.requires_grad_(False)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),
                                nn.Dropout(cfg['dropout']),nn.Linear(128,2))
        self.register_buffer('mu',torch.as_tensor(mu,dtype=torch.float32))
        self.register_buffer('sigma',torch.as_tensor(sigma,dtype=torch.float32))
    def set_stage(self,stage):
        self.train()
        if not self.tiny:
            self.backbone.eval()
            self.backbone.requires_grad_(False)
            if stage=='layer4':
                self.backbone.layer4.requires_grad_(True).train()
    def forward(self,x):
        z=self.head(self.backbone(x)).float()
        return self.mu+self.sigma*z

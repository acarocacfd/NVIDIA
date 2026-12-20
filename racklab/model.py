"""Compact 3D U-Net; no assumption of positivity for normalized CFD fields."""
import torch
from torch import nn
import torch.nn.functional as F
from .data import FEATURES, FIELDS

class Block(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv3d(ci,co,3,padding=1,bias=False),
            nn.GroupNorm(4,co),nn.SiLU(),nn.Conv3d(co,co,3,padding=1,bias=False),
            nn.GroupNorm(4,co),nn.SiLU())
    def forward(self,x):
        return self.layers(x)

class UNet3D(nn.Module):
    def __init__(self,width=16,in_channels=len(FEATURES),out_channels=len(FIELDS)):
        super().__init__()
        if width<4 or width%4:
            raise ValueError("width must be a multiple of 4")
        self.e1=Block(in_channels,width)
        self.e2=Block(width,2*width)
        self.mid=Block(2*width,4*width)
        self.d2=Block(6*width,2*width)
        self.d1=Block(3*width,width)
        self.head=nn.Conv3d(width,out_channels,1)
    def forward(self,x):
        if any(i%4 for i in x.shape[-3:]):
            raise ValueError("Spatial dimensions must be multiples of 4")
        a=self.e1(x)
        b=self.e2(F.max_pool3d(a,2))
        c=self.mid(F.max_pool3d(b,2))
        d=self.d2(torch.cat([F.interpolate(c,size=b.shape[-3:],mode="trilinear",align_corners=False),b],dim=1))
        e=self.d1(torch.cat([F.interpolate(d,size=a.shape[-3:],mode="trilinear",align_corners=False),a],dim=1))
        return self.head(e)*x[:,:1]

def masked_loss(pred,target,mask):
    mask=mask[:,None].float()
    error=(pred.float()-target.float()).square()*mask
    return error.sum()/(mask.sum()*pred.shape[1]).clamp_min(1)

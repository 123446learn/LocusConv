"""Matched CNN and graph encoder adaptations used in the encoder comparison."""
import random,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self,w,d):
        super().__init__();self.n1=nn.LayerNorm(w);self.conv=nn.Conv1d(w,w,5,padding=2*d,dilation=d)
        self.n2=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,2*w-16),nn.GELU(),nn.Linear(2*w-16,w))
    def forward(self,x):
        x=x+F.gelu(self.conv(self.n1(x).T[None])[0].T)
        return x+self.ff(self.n2(x))

class ConvEncoder(nn.Module):
    def __init__(self,w):
        super().__init__();self.input=nn.Linear(80,w);self.local=nn.Conv1d(w,w,5,padding=2)
        self.layers=nn.ModuleList([ConvBlock(w,d) for d in [1,4]])
        self.global_input=nn.Linear(80,w);self.global_layers=nn.ModuleList([ConvBlock(w,d) for d in [1,4]])
        self.fusion=nn.Linear(2*w,w);self.norm=nn.LayerNorm(w)
    def forward(self,node,graphs,global_graphs,protein):
        h=F.gelu(self.input(node));h=h+F.gelu(self.local(h.T[None])[0].T)
        for layer in self.layers:h=layer(h)
        n=len(node);coarse=F.pad(node,(0,0,0,(-n)%4)).reshape(-1,4,80).mean(1)
        g=F.gelu(self.global_input(coarse))
        for layer in self.global_layers:g=layer(g)
        return self.norm(self.fusion(torch.cat([h,g[torch.arange(n,device=h.device)//4]],1)))

class ChromLayer(nn.Module):
    def __init__(self,ic,oc):
        super().__init__();self.heads=8;self.size=oc//8;self.q=nn.Linear(2*ic,oc);self.k=nn.Linear(2*ic,oc);self.v=nn.Linear(2*ic,oc)
    def forward(self,x,edge):
        n=len(x);a=x[:,None].expand(n,n,-1);b=x[None,:].expand(n,n,-1)
        joint=torch.cat([a,b-a],-1)
        q=self.q(joint).reshape(n,n,8,self.size);k=self.k(joint).reshape(n,n,8,self.size);v=self.v(joint).reshape(n,n,8,self.size)
        d=(torch.arange(n,device=x.device)[:,None]-torch.arange(n,device=x.device)[None,:]).abs()
        weight=torch.sign(d.to(x.dtype).clamp_min(1).log()-math.log(9))
        mask=x.new_zeros((n,n));mask[edge[1],edge[0]]=1
        msg=((q*k)/math.sqrt(self.size)).softmax(-1)*v
        return (msg.reshape(n,n,-1)*weight[:,:,None]*mask[:,:,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]

class ChromEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.conv0=ChromLayer(80,32);self.conv1=ChromLayer(32,16);self.conv2=ChromLayer(16,32)
    def forward(self,x,edges):
        h0=self.conv0(x,edges[0]).relu();h=self.conv1(h0,edges[1]).relu()
        return (self.conv2(h,edges[2])+h0).relu()

def edge_samples(n,seed):
    src,dst=np.where((abs(np.arange(n)[:,None]-np.arange(n)[None,:])<=64)&(~np.eye(n,dtype=bool)))
    base=np.stack([src,dst]);rng=random.Random(int(seed))
    return [base[:,rng.sample(range(base.shape[1]),base.shape[1]//2)] for _ in range(3)]


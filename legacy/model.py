"""A contact estimator with an implicit derivative through symmetric matrix scaling."""
import hashlib
import torch
from torch import nn
from torch.nn.functional import gelu
import numpy as np

LOSSES=['log_mse_mean_cpm','poisson_per_library','nb2_per_library']

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,132),nn.GELU(),nn.Linear(132,32))
    def forward(self,h):return h+self.ff(self.norm(h))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(80,32);self.local=nn.Conv1d(32,32,5,padding=2)
        self.layers=nn.ModuleList([Block(),Block()]);self.norm=nn.LayerNorm(32)
    def forward(self,x):
        h=gelu(self.input(x));h=h+gelu(self.local(h.T[None])[0].T)
        for layer in self.layers:h=layer(h)
        return self.norm(h)

class Source(nn.Module):
    """Returns log contacts per million. Use torch.exp for inference."""
    def __init__(self):
        super().__init__();self.encoder=Encoder()
        self.decoder=nn.Sequential(nn.Linear(362,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1,bias=True))
        self.profile_head=nn.Sequential(nn.Linear(116,32),nn.GELU(),nn.Linear(32,1,bias=True))
    def forward(self,h,ij,x,base,ok):
        a,b=h[ij[:,0]],h[ij[:,1]]
        pair=torch.cat((a+b,abs(a-b),a*b),dim=1)
        core=self.decoder(torch.cat((pair,x[:,:266]),dim=1)).squeeze(-1)
        side=torch.where(ok[:,None],x[:,266:],torch.zeros_like(x[:,266:]))
        delta=self.profile_head(torch.cat((pair,side),dim=1)).squeeze(-1).clamp(-3,3)
        return base+(core+torch.where(ok,delta,torch.zeros_like(delta))).clamp(-12,12)

def unit_loss(q,y,cnt,exp,alpha,kind):
    q=q.double().clamp_min(1e-12)
    if kind==LOSSES[0]:return (torch.log1p(q)-torch.log1p(y.double())).square()
    mu=q[:,None]*exp.double()[None,:];cnt=cnt.double()
    if kind==LOSSES[1]:return (mu-cnt*torch.log(mu)+torch.lgamma(cnt+1)).mean(1)
    assert kind==LOSSES[2]
    theta=1/alpha.double()[:,None];z=torch.log1p(mu/theta)
    return (-(torch.lgamma(cnt+theta)-torch.lgamma(theta)-torch.lgamma(cnt+1)
              -theta*z+cnt*(torch.log(mu)-torch.log(theta)-z))).mean(1)

class Balanced(torch.autograd.Function):
    """Exact positive symmetric scaling; implicit fixed-point derivative.

    For Y_ij = v_ij exp(x_i+x_j), F_i=sum_j Y_ij-1=0,
    dF/dx=diag(row(Y))+Y. Backward solves this same system.
    No learnable parameters; this is a differentiable readout, not a new model.
    """
    @staticmethod
    def forward(ctx,v,ij,n,valid):
        original_dtype=v.dtype;v=v.double();ii,jj=ij.T
        A=v.new_zeros((n,n));A[ii,jj]=v;A[jj,ii]=v
        active=valid&(A.sum(1)>0);scale=A.sum(1)[active].mean();A=A/scale
        b=active.double()
        for _ in range(100):
            row=b*(A@b);b=b/torch.sqrt(torch.where(row>0,row,torch.ones_like(row)))
        for _ in range(15):
            Y=A*b[:,None]*b[None,:];row=Y.sum(1);error=row-active.double()
            if float(error.abs().max())<1e-12:break
            H=Y+torch.diag(torch.where(active,row,torch.ones_like(row)))
            delta=torch.linalg.solve(H,error);b=b*torch.exp(-delta.clamp(-1,1))
        Y=A*b[:,None]*b[None,:];row=Y.sum(1)
        assert float((row-active.double()).abs().max())<1e-9
        y=Y[ii,jj];H=Y+torch.diag(torch.where(active,row,torch.ones_like(row)))
        ctx.save_for_backward(v,y,H,ii,jj);ctx.original_dtype=original_dtype
        return y
    @staticmethod
    def backward(ctx,grad):
        v,y,H,ii,jj=ctx.saved_tensors
        direct=grad*y;r=torch.zeros_like(H[:,0]);r.index_add_(0,ii,direct);r.index_add_(0,jj,direct)
        adj=torch.linalg.solve(H,r)
        # v may be zero for measured targets; training predictions are positive.
        derivative=torch.where(v>0,y/v,torch.zeros_like(v))*(grad-adj[ii]-adj[jj])
        return derivative.to(ctx.original_dtype),None,None,None

def geometry(pp,valid,device):
    """Normal-only support; block index local to 100 bins."""
    pp=np.asarray(pp,dtype=np.int64);valid=np.asarray(valid,dtype=bool);n=len(valid)
    ii,jj=pp.T;d=jj-ii;out={}
    for w in [10,20]:
        rows=[];cols=[]
        for a in range(w):
            good=(d-a>=0)&(d-a<w)&(ii+a<n)
            cols.extend(np.flatnonzero(good));rows.extend((ii[good]+a).tolist())
        R=np.zeros((n,len(pp)),np.float64);R[rows,cols]=1
        number=R.sum(1);keep=valid&(number>=.66*(w*w-3))&(np.arange(n)>=w)&(np.arange(n)<n-w)
        ids=np.flatnonzero(keep);R=R[ids]/number[ids,None]
        slope=np.flatnonzero(np.diff(ids)==1)
        assert len(ids)>=3 and len(slope)>=2
        out[w]=dict(ids=ids,R=torch.tensor(R,dtype=torch.float64,device=device),slope=torch.tensor(slope,device=device))
    return dict(ij=torch.tensor(pp,device=device),n=n,valid=torch.tensor(valid,device=device),scales=out)

def profiles(v,geo):
    b=Balanced.apply(v,geo['ij'],geo['n'],geo['valid']);out={}
    for w,a in geo['scales'].items():
        curve=torch.log2((a['R']@b).clamp_min(1e-12));curve=curve-curve.mean()
        s=a['slope'];out[w]=(curve,curve[s+1]-curve[s])
    return out

def struct_terms(pred,target):
    return torch.stack([((pred[w][0]-target[w][0])**2).mean() for w in [10,20]]).mean(),torch.stack([((pred[w][1]-target[w][1])**2).mean() for w in [10,20]]).mean()


def model(seed):
    net=Source()
    for name,mod in net.named_modules():
        if isinstance(mod,(nn.Linear,nn.Conv1d,nn.LayerNorm)):
            salt=int(hashlib.sha256(name.encode()).hexdigest()[:8],16)
            torch.manual_seed((seed+salt)%2147483647)
            mod.reset_parameters()
    for layer in (net.decoder[-1],net.profile_head[-1]):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

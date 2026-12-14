"""CPU replay of independent H9 NC reconstruction from integer NC counts and preprocessed tracks."""
from pathlib import Path
import argparse,numpy as np,torch
from torch import nn
from torch.nn.functional import silu
from scipy.ndimage import uniform_filter
torch.set_num_threads(1)
def ts(x):return torch.as_tensor(x,device='cpu',dtype=torch.float)

def symmetric(x):return x+x.transpose(-2,-1)

def average(x,d):
    return np.bincount(d,x,minlength=39)/np.maximum(np.bincount(d,minlength=39),1)

def align(x,d,level):
    assert np.isfinite(x).all() and (x>0).all()
    return x/average(x,d)[d]*level

def linear_features(a,ct,r):
    d=a.d
    mu=average(ct/r,d)[d].clip(.015)
    x=ct/r/mu;i0,i,j=a.ids
    t=np.zeros((len(a.bs),100,100));m=t.copy()
    t[i0,i,j]=t[i0,j,i]=x;m[i0,i,j]=m[i0,j,i]=1
    base=[np.ones(len(x)),np.log((x+1)/2)]
    for iw,jw in [(1,5),(1,15),(3,3),(7,7),(15,15)]:
        num=uniform_filter(t,(1,iw,jw),mode='constant')
        den=uniform_filter(m,(1,iw,jw),mode='constant')
        sm=num/np.maximum(den,1.e-9)
        left=sm[i0,i,j];right=sm[i0,j,i]
        base.append(np.log((.5*(left+right)+.25)/1.25))
        if iw==1:base.append(abs(np.log((left+.25)/(right+.25))))
    h=np.stack(base,axis=1);u=np.log(d[:,None]/10.)
    return np.clip(np.c_[h,u*h,(u*u-.5)*h],-4,4).astype('f'),mu

def linear_infer(a,p,ct,r):
    x,mu=linear_features(a,ct,r)
    return align(np.exp((x@p).clip(-7,7)),a.d,mu)

class NormalModel(nn.Module):
    def __init__(self,tracks):
        super().__init__()
        self.tracks=tracks
        self.rows=nn.Sequential(nn.Conv1d(16,12,3,padding=1),nn.SiLU(),nn.Conv1d(12,4,3,padding=1))
        self.entry=nn.Conv2d(14,16,3,padding=1)
        self.body=nn.ModuleList([nn.Conv2d(16,16,3,dilation=i,padding=i) for i in (1,2,3,1)])
        self.out=nn.Conv2d(16,1,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        j=torch.arange(100);q=j[None,:]-j[:,None];d=q.abs()
        self.register_buffer('d',d.clamp(2,38))
        self.register_buffer('basis',torch.stack([((q>=lo)&(q<=hi)).float() for lo,hi in [(-38,-9),(-8,-2),(2,8),(9,38)]]).unsqueeze(0))
        self.register_buffer('distance',torch.log(self.d.float()/10))
    def forward(self,ct,mask,tracks,r,means=None):
        # symmetric ct contains only retained NC integer counts.
        d=self.d
        if means is None:
            num=torch.zeros(39,device=ct.device).scatter_add_(0,d.ravel(),ct.sum(0).ravel())
            den=torch.zeros(39,device=ct.device).scatter_add_(0,d.ravel(),mask.sum(0).ravel())
            means=(num/den.clamp_min(1)/r).clamp_min(.015)
        base=means[d].unsqueeze(0)*mask
        mu=base*r
        observed=(self.basis*ct.unsqueeze(1)).sum(3)
        expected=(self.basis*mu.unsqueeze(1)).sum(3)
        inputs=torch.log((observed+2.)/(expected+2.)).clamp(-3,3)
        h=self.rows(torch.cat([inputs,tracks.clamp(-4,4) if self.tracks else torch.zeros_like(tracks)],1))
        dev=torch.asinh((ct-mu)/torch.sqrt(mu+.15))
        logratio=torch.log((ct+.5)/(mu+.5))
        logrow=torch.log((ct.sum(2)+12.)/(mu.sum(2)+12.)).clamp(-2,2)
        offset=logrow.unsqueeze(2)+logrow.unsqueeze(1)
        img=torch.stack([mask,self.distance*mask,torch.log(mu+.15)*mask,dev,logratio,offset*mask],1)
        z=torch.cat([img,h.unsqueeze(3).expand(-1,-1,-1,100),h.unsqueeze(2).expand(-1,-1,100,-1)],1)
        h=silu(self.entry(z))
        for k in self.body:h=h+.5*silu(k(h))
        delta=self.out(h).squeeze(1)
        return base*torch.exp((offset+.5*symmetric(delta)).clamp(-5,5)),base

@torch.no_grad()
def infer(net,a,ct,r):
    data=symmetric(a.arrange(ct))
    levels=average(ct/r,a.d).clip(.015)
    raw=[]
    for start in range(0,len(data),12):
        sl=slice(start,start+12);inp=data[sl];ok=a.valid[sl];tracks=a.marks[sl]
        y=net(inp,ok,tracks,r,ts(levels))[0]
        q=net(inp.flip((1,2)),ok.flip((1,2)),tracks.flip(2),r,ts(levels))[0].flip((1,2))
        raw.append(.5*(q+y))
    pred=torch.cat(raw).cpu().numpy()[a.ids].astype(float)
    return align(pred,a.d,levels[a.d])


class Input:
    def __init__(self,f):
        self.pp=f['pp'];self.ct=f['count'];self.bs=f['blocks'];self.norm=f['N']
        assert np.issubdtype(self.ct.dtype,np.integer) and (self.ct>=0).all()
        i,j=self.pp.T;self.d=j-i
        self.ids=(np.searchsorted(self.bs,i//100),i%100,j%100)
        self.valid=symmetric(self.arrange(np.ones(len(i))))
        self.marks=ts(f['tracks'][self.bs[:,None]*100+np.arange(100)]).transpose(1,2).contiguous()
    def arrange(self,ct):
        x=np.zeros((len(self.bs),100,100),np.float32);x[self.ids]=ct
        return ts(x)
def replay(directory,chrom):
    root=Path(directory)
    with np.load(root/(chrom+'.npz'),allow_pickle=False) as z:a=Input(z)
    with np.load(root/(chrom+'_normal_models.npz'),allow_pickle=False) as f:model=dict(f)
    out={}
    for s in ['s7','s17','s29']:
        for kind in ['Count','Self','Linear']:
            k=kind+'_'+s
            if kind=='Linear':pred=linear_infer(a,model[k],a.ct,1.)
            else:
                net=NormalModel(kind=='Self')
                state={name:torch.from_numpy(model[k+'_'+name]) for name in net.state_dict().keys()}
                net.load_state_dict(state,strict=True);net.eval()
                pred=infer(net,a,a.ct,1.)
            out[k]=align(pred,a.d,average(a.norm,a.d)[a.d])
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--chrom',default='chr21')
    a=p.parse_args()
    new=replay(a.directory,a.chrom)
    with np.load(a.directory/(a.chrom+'.npz')) as z:
        for k,v in new.items():
            err=float(np.max(abs(v-z[k])))
            assert np.allclose(v,z[k],atol=2e-5,rtol=2e-5)
            print(a.chrom,k,'max CPM error',err)

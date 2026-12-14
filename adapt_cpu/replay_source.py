"""Stand-alone CPU front end from processed normal H9 measurements to the three RPE model outputs."""
from pathlib import Path
import argparse,numpy as np,torch
from torch import nn
from torch.nn.functional import gelu
import replay_normal,replay_adapter
torch.set_num_threads(1)
def local_rows(A,valid):
    n=len(valid);ix=np.arange(n);v=valid.astype('f')
    rows=[]
    for lo,hi in [(2,4),(4,10),(10,20),(20,40)]:
        ij=ix[:,None]+np.r_[np.arange(1-hi,1-lo),np.arange(lo,hi)][None,:]
        jj=ij.clip(0,n-1);ok=(ij==jj)*v[jj]
        x=(A[ix[:,None],jj]*ok).sum(1)/np.maximum(1,ok.sum(1));rows.append(np.log1p(x))
    return np.stack(rows,1)

class FoldData:
    def features(self, c, ij, no_protein=False):
        ij = np.sort(np.asarray(ij), axis=1)
        i, j = ij.T
        d = j - i
        n = len(self.node[c])
        a = self.arrays[c]['normal']
        node = self.node[c]
        p = self.protein[c]
        cov = node[:, 66:72]
        prefix = np.vstack([np.zeros((1, 6)), np.cumsum(p * cov, axis=0, dtype=np.float64)])
        cp = np.vstack([np.zeros((1, 6)), np.cumsum(cov, axis=0, dtype=np.float64)])
        den = cp[j + 1] - cp[i]
        interval = (prefix[j + 1] - prefix[i]) / np.maximum(den, 1e-08)
        interval_coverage = den / (d + 1)[:, None]
        x, y = (node[i].copy(), node[j].copy())
        if no_protein:
            x[:, :72] = 0
            y[:, :72] = 0
            interval[:] = 0
            interval_coverage[:] = 0
        patch = np.stack([a[np.clip(i + di, 0, n - 1), np.clip(j + dj, 0, n - 1)] for di in [-1, 0, 1] for dj in [-1, 0, 1]], axis=1)
        z = np.log1p(a[i, j])
        enrich = np.log(a[i, j] + 1e-08) - np.log(self.e0[d])
        w = np.clip((50 - d) / 20, 0, 1)
        extra = np.column_stack([np.log1p(d) / 10, 1 / (1 + d), w, z, enrich, np.log1p(patch), interval, interval_coverage]).astype(np.float32)
        return np.concatenate([x + y, np.abs(x - y), x * y, extra], axis=1).astype(np.float32)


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
        return torch.exp(base+(core+torch.where(ok,delta,torch.zeros_like(delta))).clamp(-12,12))
def prepare(z,cal,prior=None):
    pp=z['pp'];i,j=pp.T;nd=z['node'].copy();n=len(nd)
    assert np.array_equal(z['tracks'],nd[:,60:72])
    a=np.zeros((n,n),np.float32)
    l,r=z['nc_i'],z['nc_j']
    a[l,r]=a[r,l]=z['nc_count'].astype('f')*np.float32(1/14.332183)
    assert np.array_equal(a[i,j],z['N'])
    if prior is not None:
        a[i,j]=a[j,i]=prior
        nd[:,72:76]=local_rows(a,z['nc_valid'])
    f=FoldData();f.arrays={'q':{'normal':a}};f.node={'q':nd};f.protein={'q':nd[:,60:66]}
    f.e0=np.exp(np.interp(np.log1p(np.arange(n)),cal['knots'],np.log(cal['norm_dist']+1.e-8))).astype('f')
    x=f.features('q',pp)
    x-=cal['center'];x/=cal['scale'];x=np.c_[x,z['extra']]
    return x,nd
@torch.inference_mode()
def apply(z,cal,seed,x,node):
    p=z['pp'];pairs=torch.from_numpy(p);valid=torch.from_numpy(z['av'])
    d=p[:,1]-p[:,0];out=[]
    for k in ['1','2','3']:
        net=Source().eval()
        net.load_state_dict({n:torch.from_numpy(cal[k+'_'+seed+'_'+n]) for n in net.state_dict().keys()},strict=True)
        h=net.encoder(torch.from_numpy(node))
        feats=torch.tensor(np.clip((x-cal[k+'_mu'])/cal[k+'_sd'],-8,8),dtype=torch.float)
        bg=torch.tensor(cal[k+'_bg'][d],dtype=torch.float)
        result=torch.full((len(pairs),),torch.nan)
        for t in z['blocks']:
            sel=torch.as_tensor(np.flatnonzero(p[:,0]//100==t))
            result[sel]=net(h,pairs[sel],feats[sel],bg[sel],valid[sel])
        assert torch.isfinite(result).all()
        out.append(result.numpy())
    return np.mean(out,axis=0,dtype='d')
def upstream(directory,chrom):
    root=Path(directory)
    with np.load(root/(chrom+'.npz')) as f:
        z={k:f[k] for k in ('node','extra','pp','valid','blocks','N','tracks','nc_i','nc_j','nc_count','nc_valid','av')}
    with np.load(root/'RPE.npz') as f:cal=dict(f)
    pp=z['pp'];d=pp[:,1]-pp[:,0]
    z['Template']=.5*(z['N']+replay_adapter.average(z['N'],d)[d])
    z.update(replay_normal.replay(directory,chrom))
    x,node=prepare(z,cal)
    for seed in replay_adapter.SEEDS:z['Mixed_'+seed]=apply(z,cal,seed,x,node)
    del x
    for seed in replay_adapter.SEEDS:
        x,node=prepare(z,cal,z['Self_'+seed])
        z['Rebuilt_'+seed]=apply(z,cal,seed,x,node)
        del x
    return z
def generate(directory,chrom,z,which):
    with np.load(Path(directory)/(chrom+'_coefficients.npz')) as f:theta=dict(f)
    for s in replay_adapter.SEEDS:
        fs=replay_adapter.all_features(z,s)
        for m,panels in which.items():
            t,phi=replay_adapter.feature_matrix(z,s,fs,m)
            for panel in panels:
                p=theta[panel+'_'+m+'_'+s]
                yield s,m,panel,t*np.exp(np.clip(phi@p,-4,4))
            del phi
        del fs
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--chrom',choices=['chr3','chr5','chr7','chr9','chr21'],default='chr21')
    p.add_argument('--panel',choices=replay_adapter.PANELS,default='P00')
    p.add_argument('--method',choices=replay_adapter.METHODS+['Self','Linear','Count','Rebuilt','Mixed'],default='Transfer')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    z=upstream(a.directory,a.chrom)
    if a.method in replay_adapter.METHODS:
        v={s:y for s,_,_,y in generate(a.directory,a.chrom,z,{a.method:[a.panel]})}
    else:v={s:z[a.method+'_'+s] for s in replay_adapter.SEEDS}
    v['mean3']=np.mean([v[s] for s in replay_adapter.SEEDS],axis=0,dtype='d')
    v['pp']=z['pp']
    if a.output is not None:
        with a.output.open('xb') as f:np.savez_compressed(f,**v)
    print(a.chrom,a.method,len(v['pp']),'native pairs, average CPM',v['mean3'].mean())

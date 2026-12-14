"""Reproduce the matched encoders and direct readouts in Table 3 from frozen weights."""
from pathlib import Path
import argparse,sys,os
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd
import torch
from torch import nn
from torch.nn.functional import gelu
from study import ROOT,COHORTS,FOLDS,SEEDS,J,sha,configure,normal,normalized,verified,read_arrays,write
from comparators import ChromEncoder,ConvEncoder,edge_samples
from model import Source,Encoder,geometry,profiles
from evaluate import curves
from metrics import structural,calls
TOP=Path(__file__).resolve().parents[1]
W=TOP/'work' if (TOP/'work/context').is_dir() else ROOT/'summaries'
WEIGHTS=W/'encoder_weights' if (W/'encoder_weights').is_dir() else ROOT/'encoder_weights'
DIRECT=['NeuralDirect','FirstOn','FirstOff','PoolOn','PoolOff']
ALL=['ChromMixed','CNNMixed']+DIRECT
class Direct(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='NeuralDirect':
            self.encoder=Encoder()
            self.head=nn.Sequential(nn.Linear(417,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1,bias=False))
        else:
            self.core=Source()
            self.proj=nn.Linear(382,64)
            self.head=nn.Sequential(nn.Linear(99,64),nn.GELU(),nn.Linear(64,1,bias=False))
    def encode(self,n):
        return self.encoder(n) if self.kind=='NeuralDirect' else self.core.encoder(n)
    def forward(self,h,ij,ids,X,side,R):
        a,b=h[ij[:,0]],h[ij[:,1]]
        f=torch.cat([a+b,abs(a-b),a*b],1)
        if self.kind=='NeuralDirect':feature=torch.cat([h[ids],R@f,R@X,side],1)
        else:
            z=self.proj(torch.cat([f,X],1))
            g=R@gelu(z) if self.kind.startswith('First') else gelu(R@z)
            feature=torch.cat([h[ids],g,side],1)
        return self.head(feature).flatten()
def init(names,device):
    paths=J(WEIGHTS/'WEIGHTS.json');nets={}
    for k in FOLDS:
        for s in SEEDS:
            for m in names:
                fn=f'fold{k}/{m}_s{s}.pt';path=WEIGHTS/fn
                assert sha(path)==paths[fn]
                if m in DIRECT:net=Direct(m)
                else:
                    net=Source()
                    net.encoder=ConvEncoder(32) if m=='CNNMixed' else ChromEncoder()
                net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
                nets[k,s,m]=net.eval().to(device)
    return nets
def encode_graph(net,seed,node,blocks):
    n=len(node)
    out=node.new_zeros(n,32)
    for b in blocks:
        b=int(b);start=100*b;end=min(n,start+100)
        lo=max(0,min(start-14,n-128));hi=min(n,lo+128)
        v=271207+seed*1000003+n*10007+b*1009
        edges=[torch.as_tensor(x,device=node.device) for x in edge_samples(hi-lo,v)]
        z=net.encoder(node[lo:hi],edges);out[start:end]=z[start-lo:end-lo]
    return out
@torch.inference_mode()
def predict(st,c,nets,ctx,device):
    z=normal(st,c);pp=z['pp'];v=z['valid'];O=z['N'];ids=np.unique(pp[:,0]//100)
    tensor=lambda u:torch.as_tensor(u,device=device)
    node=tensor(z['node']);ij=tensor(pp);av=tensor(z['av'])
    sep=(pp[:,1]-pp[:,0])
    blocks={};details={}
    for b in ids:
        loc=100*b;ix=np.flatnonzero(pp[:,0]//100==b);blocks[b]=tensor(ix)
        if st!='RPE':continue
        g=geometry(pp[ix]-loc,v[loc:loc+100],device)
        values=profiles(tensor(O[ix]),g)
        rows=[];side=[];centers=[];segments={}
        for w,spec in g['scales'].items():
            centers.extend(loc+spec['ids']);rows.append(spec['R'].float())
            segments[w]=slice(len(centers)-len(spec['ids']),len(centers))
            nr=values[w][0].float()
            side.append(torch.stack([nr,torch.full_like(nr,float(w==20)),rows[-1]@av[blocks[b]].float()],1))
        details[b]=tensor(np.array(centers)),torch.cat(side),torch.cat(rows),segments
    values={}
    for k in FOLDS:
        xx=normalized(z['x'],ctx[k]);X=tensor(xx)
        base=tensor(ctx[k]['log_cpm'][sep].astype('f'))
        proj=X.clone();proj[~av,266:]=0
        for (fold,sd,name),net in nets.items():
            if fold!=k or (name in DIRECT and st!='RPE'):continue
            if name in DIRECT:
                h=net.encode(node)
                a=np.full((2,len(node)),np.nan)
                for b,q in blocks.items():
                    cen,side,R,seg=details[b]
                    y=net(h,ij[q],cen,proj[q],side,R)
                    for j,w in enumerate([10,20]):
                        sub=y[seg[w]]
                        a[j,cen[seg[w]].cpu().numpy()]=(sub-sub.mean()).cpu().numpy()
            else:
                h=encode_graph(net,sd,node,ids) if name=='ChromMixed' else net.encoder(node,None,None,None)
                rate=node.new_full((len(pp),),torch.nan)
                for q in blocks.values():rate[q]=net(h,ij[q],X[q],base[q],av[q]).exp()
                assert torch.isfinite(rate).all() and rate.min()>0
                a=rate.cpu().numpy()
            values.setdefault((name,'s'+str(sd)),[]).append(a)
    ans={m:np.mean(a,axis=0,dtype='d') for m,a in values.items()}
    for name in {m[0] for m in ans}:
        ans[name,'mean3']=np.mean([ans[name,'s'+str(s)] for s in SEEDS],axis=0)
    return pp,v,O,ids,ans
def assess(st,c,item):
    pp,v,O,ids,values=item
    f=ROOT/'evaluation'/(st+'_'+c+'.npz')
    assert sha(f)==J(f.parent/'RECORD.json')['files'][f.name]
    with np.load(f) as z:
        assert np.array_equal(pp,z['pp']);Y=z['Y']
    normal_curve=curves(st,pp,v,ids,O);ref=curves(st,pp,v,ids,Y)
    rows=[]
    for (name,seed),a in values.items():
        p={10:a[0],20:a[1]} if name in DIRECT else curves(st,pp,v,ids,a)
        for w in [10,20]:
            valid=v&np.isfinite(normal_curve[w])&np.isfinite(ref[w])
            assert np.isfinite(p[w][valid]).all()
            z=structural(p[w],ref[w],normal_curve[w],valid)
            z['budget_tp']=round(z['fixed_budget_boundary_recall']*z['truth'])
            rows.append(dict(study=st,chrom=c,model=name,seed=seed,kb=w*25,**z))
    return rows
def compare(out,rows):
    ref=[]
    for n,st in [('encoder','RPE'),('encoder_direct','RPE'),('factor','RPE'),('H9','H9')]:
        d=pd.read_csv(W/'context'/(n+'_metrics.csv'));ref.append(d.assign(study=st))
    key=['study','chrom','model','seed','kb']
    fields=['truth','calls','tp','budget_calls','budget_tp','precision','recall','f1','fixed_budget_boundary_recall','shape',
            'response_rmse','response_spearman','response_top20']
    x=pd.concat(ref);x=x[x.model.isin(ALL)].set_index(key)[fields]
    assert x.index.is_unique
    a=pd.concat(rows).set_index(key)[fields];assert a.index.is_unique
    d=(a-x.loc[a.index]).abs();assert not d.isna().any().any()
    d.to_csv(out/'absolute_differences.csv')
    a.reset_index().query("seed!='mean3'").groupby(['study','model','kb']).mean(numeric_only=True).to_csv(out/'summary.csv')
    info={'scores':len(d),'max':d.max().to_dict(),'changes_above_1e_6':(d>1.e-6).sum().to_dict()}
    write(out/'comparison.json',info);print(info)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all',action='store_true',help='RPE and H9. The demonstration uses RPE chromosome 22.')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',type=Path,default=ROOT/'computed/encoders')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    configure();nets=init(ALL,a.device)
    ctx={k:read_arrays(verified(f'data/fold{k}/context.npz')) for k in FOLDS}
    results=[]
    for st,chroms in COHORTS.items():
        for c in chroms:
            if not a.all and (st,c)!=('RPE','chr22'):continue
            f=a.out/(st+'_'+c+'.csv')
            fresh=pd.DataFrame(assess(st,c,predict(st,c,nets,ctx,a.device)))
            fresh.to_csv(f,index=False);results.append(fresh)
            print(st,c,len(fresh),flush=True)
    compare(a.out,results)

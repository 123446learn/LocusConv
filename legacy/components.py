"""Exact additive decomposition of full-set F1 by proximity to a control call."""
from pathlib import Path
import argparse
import pandas as pd,numpy as np
from analyse import ROOT,S,by_seed
from positions import nearest
PAIRS=[('Full','Off'),('Profiled','Off'),('Profiled','Margins'),('Poisson','Profiled'),('Full','Template'),('Linear','Template'),('Full','Linear')]
METHODS=sorted(set(sum((list(x) for x in PAIRS),[])))
def calc(path,out,draws=10000):
    out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(path/'events.csv.gz')
    x=by_seed(d[d.model.isin(METHODS)])
    core=pd.read_csv(path/'blocks.csv');b=by_seed(core[core.model.isin(METHODS)])
    stats=[];rows=[];qr=[]
    for (st,kb),z in x.groupby(['study','kb']):
        col=[]
        for ch,vals in z.groupby('chrom'):
            u=vals[(vals.model=='Off')&(vals.seed=='s7')]
            truth=set(u.loc[u.truth==1,'bin25']);normal=set(u.loc[u.normal==1,'bin25'])
            dist=nearest(truth,normal)
            obj=vals[vals.truth==1].copy()
            obj['g']=obj.bin25.map(dist).clip(upper=2).astype(int)
            obj['block']=obj.bin25//100
            hit=obj.groupby(['model','seed','block','g'])[['default','fixed']].sum().unstack('g').fillna(0)
            hit.columns=[a+str(k) for a,k in hit.columns]
            keep=['truth','calls','tp','budget_tp']
            a=b[(b.study==st)&(b.kb==kb)&(b.chrom==ch)].set_index(['model','seed','block'])[keep].join(hit,how='left').fillna(0)
            for t,n in [('default','tp'),('fixed','budget_tp')]:
                assert (a[[t+str(i) for i in range(3)]].sum(axis=1)==a[n]).all()
            col.append(a.reset_index().assign(chrom=ch))
        v=pd.concat(col)
        v.assign(study=st,kb=kb).to_csv(out/f'blocks_{st}_{kb}.csv',index=False)
        for ng in [4,1]:
            rng=np.random.default_rng(261213+ng*100+(st=='H9'))
            f=[];quota=[]
            names=['truth','calls','default0','default1','default2','fixed0','fixed1','fixed2']
            for ch,z0 in v.groupby('chrom',sort=True):
                a=z0.assign(group=z0.block//ng).groupby(['group','model','seed'])[names].sum().unstack(['model','seed'])
                t=a.reindex(columns=pd.MultiIndex.from_product([names,METHODS,S])).values
                w=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=draws)
                y=(np.vstack([np.ones(len(t)),w])@t).reshape(draws+1,8,len(METHODS),3)
                f.append((2*y[:,2:5]/(y[:,0:1]+y[:,1:2])).mean(3))
                quota.append((y[:,5:8]/y[:,0:1]).mean(3))
            for metric,ar in [('f1',f),('fixed_budget_boundary_recall',quota)]:
                avg=np.mean(ar,axis=0)
                for left,right in PAIRS:
                    e=avg[:,:,METHODS.index(left)]-avg[:,:,METHODS.index(right)]
                    assert np.isfinite(e).all()
                    for g,key in enumerate(['same','one','other','all','not_same']):
                        vec=e[:,g] if g<3 else e[:,int(g==4):].sum(1)
                        lo,hi=np.quantile(vec[1:],[.025,.975])
                        stats.append(dict(study=st,kb=kb,Mb=2.5*ng,metric=metric,first=left,second=right,stratum=key,delta=vec[0],lo=lo,hi=hi,draws=draws))
    df=pd.DataFrame(stats)
    df.to_csv(out/'components.csv',index=False)
    print(df.query("kb==250 and Mb==10 and first=='Profiled' and second=='Off' and metric=='f1'").round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=ROOT/'all_results')
    p.add_argument('--out',type=Path,default=ROOT/'components')
    args=p.parse_args();calc(args.in_dir,args.out)

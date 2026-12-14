"""Paired uncertainty on scalar comparisons, ordered aggregation and contact errors."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
import analyse as a
from pool import POOL
FAMILY=[('Full','Off'),('Poisson','Off'),('Profiled','Off'),('Profiled','Margins'),('Poisson','Profiled'),('Margins','Off')]
N=10000
def errorboot(data,ng,rg):
    ids=['pairs','balanced_pairs'];dims=['raw_cpm_rmse','log1p_cpm_rmse','balanced_rmse']
    allchr=[]
    for c,z in data.groupby('chrom',sort=True):
        z=z.assign(group=z.block//ng)
        for j,name in enumerate(dims):z[name]=z[name]**2*z[ids[int(j==2)]]
        v=z.groupby(['group','model','seed'])[ids+dims].sum().unstack(['model','seed'])
        x=v.reindex(columns=pd.MultiIndex.from_product([ids+dims,POOL,a.S])).values
        assert np.isfinite(x).all()
        w=rg.multinomial(len(x),np.full(len(x),1/len(x)),size=N)
        sums=(np.vstack([np.ones(len(x)),w])@x).reshape(N+1,5,len(POOL),3)
        err=np.sqrt(sums[:,2:]/sums[:,[0,0,1]])
        allchr.append(err.mean(-1))
    return np.mean(allchr,axis=0).transpose(0,2,1),dims
def interval(s,k,models,values,measures,tag,pairs,out):
    for j,m in enumerate(measures):
        x=np.stack([values[:,models.index(left),j]-values[:,models.index(right),j] for left,right in pairs],axis=1)
        assert np.isfinite(x).all()
        max_dev=np.quantile(abs(x[1:]-x[0]).max(1),.95)
        lo,hi=np.quantile(x[1:],[.025,.975],axis=0)
        for index,(left,right) in enumerate(pairs):
            point=x[0,index]
            out.append(dict(study=s,kb=k,pooling=tag,metric=m,first=left,second=right,delta=point,lo=lo[index],hi=hi[index],
                simultaneous_lo=point-max_dev,simultaneous_hi=point+max_dev,n_contrasts=len(pairs),n_draws=N))
def run(core,alt,out):
    out.mkdir(parents=True,exist_ok=True)
    def select(p,file):
        z=pd.read_csv(p/(file+'.csv'))
        return z[z.seed.isin(a.S)&z.model.isin(POOL)]
    x=select(core,'blocks')
    errors=select(core,'errors')
    methods=['Geo'+m for m in POOL]+['Pre'+m for m in POOL]
    blocks=[x];scores=[select(core,'metrics')]
    if alt:
        blocks.append(pd.read_csv(alt/'blocks.csv').query('seed!="mean3"'))
        scores.append(pd.read_csv(alt/'metrics.csv').query('seed!="mean3"'))
    z=pd.concat(blocks)
    score=pd.concat(scores)
    agg=a.macro(score,['study','kb','model'])
    agg.to_csv(out/'pool_means.csv',index=False)
    a.MAIN=list(POOL)+(methods if alt else [])
    records=[]
    for (s,k),d in z.groupby(['study','kb']):
        for ng in [4,1]:
            rg=lambda:np.random.default_rng(261213+ng*100+(s=='H9'))
            v,_=a.boot(d,ng,rg(),N)
            assert all(np.isclose(v[0,j,0],agg[(agg.study==s)&(agg.kb==k)&(agg.model==m)].iloc[0].f1) for j,m in enumerate(a.MAIN))
            tab=[]
            mlist=['f1','fixed_budget_boundary_recall','budget_f1']
            interval(s,k,a.MAIN,v,mlist,'Arithmetic',FAMILY,tab)
            if alt:
                for pref in ['Geo','Pre']:
                    interval(s,k,a.MAIN,v,mlist,pref,[(pref+a,pref+b) for a,b in FAMILY],tab)
                    interval(s,k,a.MAIN,v,mlist,pref+'_change',[(pref+m,m) for m in POOL],tab)
            if k==250:
                e,names=errorboot(errors[errors.study==s],ng,rg())
                interval(s,0,POOL,e,names,'Arithmetic',FAMILY,tab)
                pd.DataFrame(e[0],columns=names,index=POOL).to_csv(out/(s+'_error.csv'))
            records.extend([dict(Mb=ng*2.5,**r) for r in tab])
    y=pd.DataFrame(records)
    y.to_csv(out/'paired_uncertainty.csv',index=False)
    print(y.query("metric=='f1' and kb==250 and Mb==10 and pooling=='Arithmetic'")[['study','first','second','delta','simultaneous_lo','simultaneous_hi']].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--core',type=Path,default=a.ROOT/'all_results')
    p.add_argument('--extra',type=Path,default=a.ROOT/'pool_results')
    p.add_argument('--out',type=Path,default=a.ROOT/'robustness')
    p.add_argument('--core-only',action='store_true')
    arg=p.parse_args();run(arg.core,None if arg.core_only else arg.extra,arg.out)

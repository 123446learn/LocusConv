"""Recover H9 paired intervals directly from block counts, profile correlations and squared errors."""
from pathlib import Path
import argparse,os
for item in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[item]='1'
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1]
W=P/'work' if (P/'work/context').exists() else P/'summaries'
CH=['chr3','chr5','chr7','chr9','chr21']
N=10000
def aggregate(dest):
    D=W/'h9_blocks'
    keys=['chrom','model','panel','seed','kb','block']
    d=pd.read_csv(D/'adapt_counts.csv.gz').merge(pd.read_csv(D/'adapt_shape_error.csv.gz'),on=keys,validate='1:1',how='outer')
    assert len(d)==292600 and not d.isna().any().any()
    d=d[d.seed!='mean3'].copy()
    d=pd.concat([d[d.seed!='fixed']]+[d[d.seed=='fixed'].assign(seed=s) for s in ['s7','s17','s29']],ignore_index=True)
    names=d[['panel','model']].drop_duplicates().sort_values(['panel','model'])
    pm=list(names.itertuples(index=False,name=None));ns=len(pm)
    order=pd.MultiIndex.from_tuples([(p,m,s) for p,m in pm for s in ['s7','s17','s29']],names=['panel','model','seed'])
    def budget(p):return {'Z':'Zero','P':'10Mb','Q':'40Mb','A':'All'}[p[0]]
    ids={}
    for i,(p,m) in enumerate(pm):ids.setdefault((budget(p),m),[]).append(i)
    def ctx(s):return pd.read_csv(W/'context'/('adapt_'+s+'.csv'))
    col=['budget_name','kb','metric','contrast','group_mb','diff','lo','hi']
    subset=['f1','fixed_budget_boundary_recall','rmse','shape']
    ref=pd.concat([ctx(k)[col] for k in ['intervals','precision_intervals','key_intervals']])
    ref=ref[ref.metric.isin(subset)]
    assert (ref.groupby(col[:5])[col[5:]].agg(lambda a:a.max()-a.min())<1.e-10).all().all()
    ref=ref.drop_duplicates(col[:5])
    rows=[];rng=np.random.default_rng(20261213)
    for kb in (250,500):
        for size in (4,1):
            estimates={m:np.zeros((N+1,ns)) for m in subset}
            for c in CH:
                q=d[(d.chrom==c)&(d.kb==kb)]
                fields=['truth','tp','calls','budget_tp','n_response','squared_error_sum','n_shape','shape_sum']
                group=q.groupby([q.block//size,'panel','model','seed'])[fields].sum()
                def a(field):
                    x=group[field].unstack(['panel','model','seed']).loc[:,order].values.astype('d')
                    assert np.isfinite(x).all()
                    return x
                n=len(a('truth'))
                w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=N)])
                def denom(f):
                    x=a(f);assert (x==x[:,0,None]).all()
                    y=w@x[:,0,None];assert y.min()>0;return y
                truth=denom('truth');nr=denom('n_response');nc=denom('n_shape')
                def add(metric,s):
                    estimates[metric]+=s.reshape(N+1,ns,3).mean(2)/5.
                add('f1',2*(w@a('tp'))/(w@a('calls')+truth))
                add('fixed_budget_boundary_recall',(w@a('budget_tp'))/truth)
                add('shape',(w@a('shape_sum'))/nc)
                add('rmse',np.sqrt((w@a('squared_error_sum'))/nr))
            selected=ref[(ref.kb==kb)&(ref.group_mb==2.5*size)]
            for item in selected.itertuples(index=False):
                def scores(name):
                    ind=ids.get((item.budget_name,name)) or ids['Zero',name]
                    return estimates[item.metric][:,ind].mean(1)
                left,right=item.contrast.split('-')
                u=scores(left)-scores(right)
                low,high=np.quantile(u[1:],[.025,.975])
                diff=np.array([u[0]-item.diff,low-item.lo,high-item.hi])
                rec={key:getattr(item,key) for key in col[:5]}
                rows.append(dict(**rec,estimate=u[0],lo=low,hi=high,max_difference=abs(diff).max()))
            print(kb,size*2.5,len(rows),'paired intervals',flush=True)
    t=pd.DataFrame(rows)
    dest.mkdir(parents=True,exist_ok=True)
    t.to_csv(dest/'h9_intervals.csv',index=False)
    print('Maximum absolute difference',t.max_difference.max(),flush=True)
    assert t.max_difference.max()<1.e-9
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=P/'computed/h9_intervals')
    aggregate(p.parse_args().out)

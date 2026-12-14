"""Paired differences of differences for each pair of terms, conditional on the third."""
from pathlib import Path
import argparse,itertools
import pandas as pd,numpy as np
import analyse,robustness
from nested_effects import MODELS,SWITCHES,N
from study import ROOT,sha,J
def interactions(st,kb,mb,field,x,seed):
    assert x.shape==(N+1,8)
    specs=[];series=[]
    for (a,u),(b,v) in itertools.combinations(SWITCHES.items(),2):
        c=next(t for t in SWITCHES if t not in [a,b])
        for value in [0,1]:
            base=value*SWITCHES[c]
            first=x[:,base+u+v]-x[:,base+u]
            second=x[:,base+v]-x[:,base]
            specs.append(dict(term_a=a,term_b=b,held=c,held_on=value,
                         adding_b_with_a=first[0],adding_b_without_a=second[0]))
            series.append(first-second)
    r=np.stack(series,axis=1)
    assert np.isfinite(r).all()
    lo,hi=np.quantile(r[1:],[.025,.975],axis=0)
    crit=float(np.quantile(abs(r[1:]-r[0]).max(axis=1),.95))
    return [dict(study=st,kb=kb,group_mb=mb,metric=field,**info,delta=r[0,k],lo=lo[k],hi=hi[k],
            simultaneous_lo=r[0,k]-crit,simultaneous_hi=r[0,k]+crit,draws=N,bootstrap_seed=seed)
            for k,info in enumerate(specs)]
def run(orig,extra,out):
    out.mkdir(exist_ok=True,parents=True)
    def recover(name):
        parts=[]
        for d in [orig,extra]:
            assert sha(d/name)==J(d/'RESULTS.json')['tables'][name]['sha256']
            parts.append(pd.read_csv(d/name,float_precision='round_trip'))
        x=pd.concat(parts,ignore_index=True)
        return x[x.seed.isin(analyse.S)&x.model.isin(MODELS)].copy()
    b,e,m=map(recover,['blocks.csv','errors.csv','metrics.csv'])
    rows=[]
    analyse.MAIN=MODELS
    robustness.POOL=MODELS
    for st in ['RPE','H9']:
        for n in [4,1]:
            seed=261213+100*n+int(st=='H9')
            values,keys=robustness.errorboot(e[e.study==st],n,np.random.default_rng(seed))
            for j,metric in enumerate(keys):
                rows.extend(interactions(st,0,n*2.5,metric,values[:,:,j],seed))
            for kb in [250,500]:
                values,_=analyse.boot(b.query('study==@st and kb==@kb'),n,np.random.default_rng(seed),N)
                for j,key in enumerate(['f1','fixed_budget_boundary_recall','budget_f1']):
                    rows.extend(interactions(st,kb,n*2.5,key,values[:,:,j],seed))
    table=pd.DataFrame(rows)
    assert len(table)==216
    table.to_csv(out/'interactions.csv',index=False)
    x=m[m.kb==250].set_index(['study','chrom','seed','model']).matrix_rmse.unstack('model')
    assert len(x)==33 and x.notna().all().all()
    x['without_shares']=x.PairTotal-x.Profiled
    x['with_shares']=x.Poisson-x.BlockShape
    x['interaction']=x.with_shares-x.without_shares
    x=x.reset_index()
    x.to_csv(out/'paired_errors.csv',index=False)
    keytab=table.query('held=="pair" and held_on==1 and group_mb==10 and metric=="log1p_cpm_rmse"').set_index('study')
    np.testing.assert_allclose(x.groupby('study').interaction.mean().sort_index(),keytab.delta.sort_index(),atol=1.e-10)
    print(keytab[['adding_b_with_a','adding_b_without_a','delta','lo','hi','simultaneous_lo','simultaneous_hi']].to_string())
    print(x.assign(negative=x.without_shares<0,positive=x.with_shares>0,reversal=(x.without_shares<0)&(x.with_shares>0)).groupby('study')[['negative','positive','reversal']].sum().to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'all_results')
    p.add_argument('--extra',type=Path,default=ROOT/'nested_results')
    p.add_argument('--out',type=Path,default=ROOT/'computed/intensity')
    a=p.parse_args()
    run(a.base,a.extra,a.out)

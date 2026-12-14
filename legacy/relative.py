"""Secondary contrasts on the percentage scale. Uses the original bootstrap groups and weights."""
import argparse,os
from pathlib import Path
import numpy as np,pandas as pd
from robustness import errorboot,POOL,N
from analyse import ROOT,S
def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    data=pd.read_csv(ROOT/'all_results/errors.csv')
    data=data[data.seed.isin(S)&data.model.isin(POOL)]
    metric=pd.read_csv(ROOT/'all_results/metrics.csv')
    metric=metric[metric.seed.isin(S)&metric.model.isin(POOL)]
    pair='Profiled';joint='Poisson'
    detailed=[];records=[]
    for st,v in data.groupby('study'):
        for ng in [4,1]:
            seed=261213+ng*100+(st=='H9')
            vals,labels=errorboot(v,ng,np.random.default_rng(seed))
            for i,k in enumerate(labels):
                x,y=vals[:,POOL.index(pair),i],vals[:,POOL.index(joint),i]
                for scale,q in [('relative_reduction_percent',100*(1-y/x)),('absolute_difference',y-x)]:
                    lo,hi=np.quantile(q[1:],[.025,.975])
                    records.append(dict(study=st,Mb=ng*2.5,first=joint,second=pair,field=k,scale=scale,
                                        estimate=q[0],lo=lo,hi=hi,draws=N,bootstrap_seed=seed))
        f='log1p_cpm_rmse';inds=['chrom','seed','model']
        x=v.assign(sq=v[f]**2*v.pairs).groupby(inds)[['sq','pairs']].sum()
        t=np.sqrt(x.sq/x.pairs).unstack('model')
        row=pd.DataFrame(dict(pair=t[pair],joint=t[joint],reduction_percent=100*(1-t[joint]/t[pair])))
        for kb in [250,500]:
            y=metric.query('study==@st & kb==@kb').pivot(index=['chrom','seed'],columns='model',values='f1')
            row['pair_minus_structure_f1_'+str(kb)]=y[pair]-y.Off
            row['joint_minus_pair_f1_'+str(kb)]=y[joint]-y[pair]
            row['nb_minus_structure_f1_'+str(kb)]=y.Full-y.Off
        detailed.append(row.assign(study=st).reset_index())
    intervals=pd.DataFrame(records);by_seed=pd.concat(detailed)
    assert len(by_seed)==33 and by_seed[['chrom','seed','study']].duplicated().sum()==0
    for st,a in by_seed.groupby('study'):
        x=intervals.query("study==@st & scale=='relative_reduction_percent' & field=='log1p_cpm_rmse'")
        assert np.allclose(x.estimate,100*(1-a.joint.mean()/a.pair.mean()))
    intervals.to_csv(dest/'relative_intervals.csv',index=False)
    by_seed.to_csv(dest/'matched_seeds.csv',index=False)
    print(intervals.query("field=='log1p_cpm_rmse' and scale=='relative_reduction_percent'").to_string(index=False))
    print(by_seed.groupby('study')[['reduction_percent','pair_minus_structure_f1_250','pair_minus_structure_f1_500']].agg(lambda s:(s>0).sum()))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'computed/sensitivity')
    run(p.parse_args().out)

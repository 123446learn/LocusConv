"""All conditional contrasts for the eight combinations of pair, bin-share and total supervision."""
from pathlib import Path
import argparse,os,json,itertools
import numpy as np,pandas as pd
import analyse
import robustness
from study import J,sha,ROOT
MODELS=['Off','BlockTotal','BinShare','Margins','Profiled','PairTotal','BlockShape','Poisson']
SWITCHES={'pair':4,'bin_share':2,'block_total':1}
PAIRS=[(op,i+bit,i) for op,bit in SWITCHES.items() for i in range(8) if not(i&bit)]
N=10000
def diff(st,kb,mb,field,x,seed):
    assert x.shape==(N+1,8) and np.isfinite(x).all()
    y=np.stack([x[:,i]-x[:,j] for _,i,j in PAIRS],axis=1)
    def stats(vals,family):
        crit=float(np.quantile(abs(vals[1:]-vals[0]).max(axis=1),.95))
        lo,hi=np.quantile(vals[1:],[.025,.975],axis=0)
        out=[]
        for r,(op,first,second) in enumerate(family):
            e=vals[0,r]
            out.append(dict(study=st,kb=kb,group_mb=mb,metric=field,added=op,first=first,second=second,
                delta=e,lo=lo[r],hi=hi[r],simultaneous_lo=e-crit,simultaneous_hi=e+crit,draws=N,bootstrap_seed=seed))
        return out
    marg=y.reshape(N+1,3,4).mean(axis=2)
    return stats(y,[(op,MODELS[i],MODELS[j]) for op,i,j in PAIRS]),stats(marg,[(op,'On','Off') for op in SWITCHES])
def run(old,new,out):
    out.mkdir(exist_ok=True,parents=True)
    for p in [old,new]:
        for filename,row in J(p/'RESULTS.json')['tables'].items():assert sha(p/filename)==row['sha256']
    def merged(f):
        x=pd.concat([pd.read_csv(p/(f+'.csv'),float_precision='round_trip') for p in [old,new]],ignore_index=True)
        return x[x.model.isin(MODELS)].copy()
    m,b,r=map(merged,['metrics','blocks','errors'])
    keys=['study','chrom','model','seed']
    assert len(m)==704 and not m.duplicated(keys+['kb']).any() and not r.duplicated(keys+['block']).any()
    assert (m.groupby(['study','chrom','kb'])[['n_pairs','truth','blocks','budget','n_shape','n_response']].nunique()==1).all().all()
    check=b.groupby(keys+['kb'])[['tp','truth','calls','budget_tp','budget_calls']].sum()
    assert check.equals(m.set_index(keys+['kb'])[check.columns].sort_index())
    mask=lambda df:df[df.seed.isin(analyse.S)].copy()
    mx=mask(m);b=mask(b);r=mask(r)
    assert len(mx)==528 and (mx.budget==mx.budget_calls).all()
    def save(x,n):x.to_csv(out/(n+'.csv'),index=False)
    base=['study','kb','model']
    macro=analyse.macro(mx,base)
    save(macro,'macro')
    save(analyse.macro(mx,base+['chrom']),'chromosome')
    save(analyse.macro(mx,base+['seed']),'seed')
    save(analyse.macro(m[m.seed=='mean3'],base),'mean_map')
    save(mx,'per_fit_scores')
    tables=[]
    for i,name in enumerate(['raw_cpm_rmse','log1p_cpm_rmse','balanced_rmse']):
        denom='balanced_pairs' if i==2 else 'pairs'
        values=r.assign(sq=(r[name]**2)*r[denom]).groupby(keys)[[denom,'sq']].sum()
        tables.append(np.sqrt(values.sq/values[denom]).rename(name))
    err=pd.concat(tables,axis=1).reset_index()
    emean=analyse.macro(err,['study','model'])
    save(err,'per_fit_errors')
    save(emean,'errors')
    for st in ['RPE','H9']:
        for model in MODELS:
            row=macro.query("study==@st and model==@model")
            a=emean.query("study==@st and model==@model").log1p_cpm_rmse.item()
            assert np.allclose(row.matrix_rmse,a,rtol=1e-9,atol=1e-9)
    analyse.MAIN=MODELS
    robustness.POOL=MODELS
    rows=[];means=[];detail=[]
    for st in ['RPE','H9']:
        for ng in [4,1]:
            seed=261213+ng*100+int(st=='H9')
            values,dims=robustness.errorboot(r[r.study==st],ng,np.random.default_rng(seed))
            for j,field in enumerate(dims):
                expected=emean.query('study==@st').set_index('model').loc[MODELS,field]
                np.testing.assert_allclose(expected,values[0,:,j],atol=1e-10)
                one,avg=diff(st,0,ng*2.5,field,values[:,:,j],seed)
                rows.extend(one);means.extend(avg)
            for kb in [250,500]:
                values,details=analyse.boot(b.query('study==@st and kb==@kb'),ng,np.random.default_rng(seed),N)
                if kb==250:detail.extend([dict(study=st,group_mb=ng*2.5,**q) for q in details])
                for j,field in enumerate(['f1','fixed_budget_boundary_recall','budget_f1']):
                    expected=macro.query('study==@st and kb==@kb').set_index('model').loc[MODELS,field]
                    np.testing.assert_allclose(expected,values[0,:,j],atol=1e-10)
                    one,avg=diff(st,kb,ng*2.5,field,values[:,:,j],seed)
                    rows.extend(one);means.extend(avg)
    table=pd.DataFrame(rows);main=pd.DataFrame(means)
    assert len(table)==432 and len(main)==108
    save(table,'effects');save(main,'average_effects');save(pd.DataFrame(detail),'groups')
    stats=pd.DataFrame([dict(model=key,pair=int(i&4>0),bin_share=int(i&2>0),block_total=int(i&1>0)) for i,key in enumerate(MODELS)])
    save(stats,'terms')
    print(macro.query('kb==250').merge(emean)[['study','model','f1','fixed_budget_boundary_recall','shape','response_rmse','log1p_cpm_rmse','balanced_rmse']].sort_values(['study','model']).round(5).to_string(index=False))
    print(len(table),'conditional effects and',len(main),'mean effects')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=ROOT/'all_results')
    p.add_argument('--extra',type=Path,default=ROOT/'nested_results')
    p.add_argument('--out',type=Path,default=ROOT/'computed/nested')
    opt=p.parse_args();run(opt.base,opt.extra,opt.out)

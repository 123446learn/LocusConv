"""Reconstruct conditional and input contrasts from the two submitted score archives."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

MODELS = ['Off','Profiled','BinShare','BlockShape','BlockTotal','PairTotal','Margins','Poisson']
SEEDS = ['s7','s17','s29']
COLS = ['tp','calls','truth']
STUDIES = ['H9','PP2','HeLa']
N = 10000
INPUTS = ['Six tracks','Tracks withheld at inference','Contact only']
def select(a):
    return a[a.model.isin(MODELS)&a.seed.isin(SEEDS)].copy()
def f1(x):
    tp, calls, truth = np.moveaxis(x,-3,0)
    assert ((calls+truth)>0).all()
    return 2*tp/(calls+truth)
def pair(y):
    return (y[...,1::2]-y[...,::2]).mean(-1)
def resamples(data,seed):
    rng = np.random.default_rng(seed)
    draws = []
    fields = pd.MultiIndex.from_product([COLS,MODELS,SEEDS])
    for chrom,b in data.groupby('chrom',sort=True):
        tbl = b.groupby([b.block//4,'model','seed'])[COLS].sum().unstack(['model','seed'])
        a = tbl.reindex(columns=fields).to_numpy(dtype=float)
        assert np.isfinite(a).all()
        n = len(a)
        w = rng.multinomial(n,np.full(n,1/n),size=N)
        counts = (np.vstack([np.ones(n),w]) @ a).reshape(N+1,3,len(MODELS),len(SEEDS))
        draws.append(f1(counts).mean(-1))
    return 100*np.mean(draws,axis=0)
def point(v):
    return np.quantile(v[1:],[.025,.975])
def halfwidth(v):
    return np.quantile(abs(v[1:]-v[0]).max(axis=1),.95)

KEYS = ['study','chrom','model','seed','kb']
def read(z,n):
    with z.open(n) as f:
        return pd.read_csv(f,compression='gzip' if n.endswith('.gz') else None)

def checked_scores(blocks,scores):
    # All F1 calculations start with TP, calls and reference counts.
    assert not blocks.duplicated(KEYS+['block']).any()
    assert not scores.duplicated(KEYS).any()
    assert (blocks.groupby(['study','chrom','block','kb'])[['centers','truth']].nunique()==1).all().all()
    t = blocks.groupby(KEYS)[COLS].sum()
    ref = scores.set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(t.index,ref.index)
    np.testing.assert_array_equal(t,ref[COLS])
    t['f1'] = 2*t.tp/(t.truth+t.calls)
    np.testing.assert_allclose(t.f1,ref.f1,rtol=0,atol=1.e-10)
    np.testing.assert_allclose(ref.matrix_rmse**2,ref.matrix_mse,rtol=1.e-8,atol=1.e-10)
    t['matrix_rmse'] = ref.matrix_rmse
    t['n_pairs'] = ref.n_pairs
    return t.reset_index()

def restrict(x,study,kb):
    return x[(x.study==study)&(x.kb==kb)]
def add_ci(row,vals,hw):
    lo,hi = point(vals)
    row.update(effect=vals[0],point_low=lo,point_high=hi,sim_low=vals[0]-hw,sim_high=vals[0]+hw)
    return row
def validate_ci(row,original):
    np.testing.assert_allclose([row[k] for k in ['effect','point_low','point_high']],original,atol=2.e-8,rtol=1.e-9)
def run(E,T):
    data = {}
    a = select(pd.concat([read(E,x+'/blocks.csv') for x in ['all_results','nested_results']]))
    u = select(read(T,'blocks.csv'))
    m = select(read(T,'matched/blocks.csv'))
    six = checked_scores(a,read(E,'summaries/nested/per_fit_scores.csv'))
    _ = checked_scores(u,select(read(T,'scores.csv')))
    matched = checked_scores(m,select(read(T,'matched/scores.csv')))
    # The submitted matrix MSE includes PP2 chr9 block 16 even though ICE failed there.
    # Reconstruct chromosome RMSEs from local squared errors where support is identical.
    details = select(pd.concat([read(T,f) for f in T.namelist()
                                if f.startswith('matched/details/') and f.endswith('/errors.csv.gz')]))
    k = KEYS[:-1]
    err = details.assign(sq=details.pairs*details.log1p_cpm_rmse**2).groupby(k)[['pairs','sq']].sum()
    ref = matched[matched.kb==250].set_index(k).sort_index()
    pd.testing.assert_index_equal(err.index,ref.index)
    delta = ref.n_pairs-err.pairs
    idx = ref.index
    excl = (idx.get_level_values('study')=='PP2') & (idx.get_level_values('chrom')=='chr9')
    np.testing.assert_array_equal(delta,2960*excl)
    np.testing.assert_allclose(np.sqrt(err.sq/err.pairs)[~excl],ref.matrix_rmse[~excl],atol=1.e-9)
    # Six-track main analyses use 12 conditional switches and three averaged switches.
    eff = read(E,'summaries/nested/effects.csv')
    avg = read(E,'summaries/nested/average_effects.csv')
    rows=[]; sensitivity=[]
    for kb in (250,500):
        for st,seed in [('RPE',261613),('H9',261614)]:
            b = restrict(a,st,kb)
            s = restrict(six,st,kb)
            x = resamples(b,seed)
            base = s.groupby('model').f1.mean().loc[MODELS].to_numpy()*100
            np.testing.assert_allclose(x[0],base,atol=1.e-9)
            swaps = np.column_stack([x[:,i+j]-x[:,i] for j in [1,2,4] for i in range(8) if not i&j])
            main = swaps.reshape(N+1,3,4).mean(axis=2)
            h12,h3=halfwidth(swaps),halfwidth(main)
            for key,vals,h,group in [('Mean pair effect',pair(x),h3,3),
                                     ('Pairs + shares - full Poisson',x[:,3]-x[:,7],h12,12)]:
                row = add_ci(dict(study=st,kb=kb,contrast=key,family_size=group,rng=seed),vals,h)
                which = avg[avg.added=='pair'] if group==3 else eff[eff.second=='BlockShape']
                z = restrict(which[(which.group_mb==10)&(which.metric=='f1')],st,kb).iloc[0]
                ci = [z.delta,z.lo,z.hi,z.simultaneous_lo,z.simultaneous_hi] if group==3 else [
                    -z.delta,-z.hi,-z.lo,-z.simultaneous_hi,-z.simultaneous_lo]
                np.testing.assert_allclose([row[k] for k in ['effect','point_low','point_high','sim_low','sim_high']],
                                           np.array(ci)*100,atol=1.e-8)
                rows.append(row)
            def append(method,name,values,count):
                sensitivity.append(dict(study=st,kb=kb,method=method,chrom=name,n_blocks=count,
                                        effect=pair(values)*100))
            def count(df):
                return len(df[['chrom','block']].drop_duplicates())
            append('equal chromosomes','all',base/100,count(b))
            for c in sorted(s.chrom.unique()):
                for kind,sub in [('omit',s[s.chrom!=c]),('individual',s[s.chrom==c])]:
                    n=count(b[b.chrom.isin(sub.chrom)])
                    append(kind,c,sub.groupby('model').f1.mean().loc[MODELS].to_numpy(),n)
            p=s.groupby(['seed','model'])[COLS].sum()
            pooled = (2*p.tp/(p.truth+p.calls)).groupby('model').mean()
            append('pool counts by seed','all',pooled.loc[MODELS].to_numpy(),count(b))
    data['six_track'] = pd.DataFrame(rows)
    data['chromosome_checks'] = pd.DataFrame(sensitivity)
    # Hold H9 evaluation support fixed before taking paired differences between input settings.
    support=[]; conditions=[]; diffs=[]
    for kb in (250,500):
        xs=[]; template=None
        for tag,z in zip(INPUTS,[a,u,m]):
            z=restrict(z,'H9',kb)
            z=z[z.chrom.isin(['chr3','chr5','chr7','chr9'])]
            tab=z[['chrom','block','centers','truth']].drop_duplicates().sort_values(['chrom','block']).reset_index(drop=True)
            assert len(tab)==253 and len(z)==253*24
            if template is None:
                template=tab
                support.append(tab.assign(kb=kb))
            else:pd.testing.assert_frame_equal(template,tab)
            xs.append(pair(resamples(z,261615)))
        vals=np.column_stack(xs)
        h=halfwidth(vals)
        for i,label in enumerate(INPUTS):
            conditions.append(add_ci(dict(kb=kb,setting=label,n_blocks=253,rng=261615),vals[:,i],h))
        pairs=[(0,1),(0,2),(1,2)]
        delta=np.column_stack([xs[i]-xs[j] for i,j in pairs]); h=halfwidth(delta)
        for r,(i,j) in enumerate(pairs):
            diffs.append(add_ci(dict(kb=kb,first=INPUTS[i],second=INPUTS[j],rng=261615),delta[:,r],h))
    data['h9_common_blocks']=pd.concat(support,ignore_index=True)
    data['h9_inputs']=pd.DataFrame(conditions)
    data['h9_differences']=pd.DataFrame(diffs)
    # Frozen, contact-only RPE models. Repeat exactly the existing marginal intervals.
    cond='Pairs + shares - full Poisson'
    reported=read(T,'matched/effects.csv')
    vals={}; errors=[]; rows=[]
    for kb in (250,500):
        for i,st in enumerate(STUDIES):
            s=restrict(matched,st,kb)
            x=resamples(restrict(m,st,kb),261615+i)
            vals[kb,st]=x[:,3]-x[:,7]
            for sd in SEEDS+['mean scores']:
                d=s if sd=='mean scores' else s[s.seed==sd]
                g=d.groupby('model')[['f1','matrix_rmse']].mean()
                p,q=g.loc['Poisson'],g.loc['BlockShape']
                errors.append(dict(study=st,kb=kb,seed=sd,poisson_f1=p.f1,ps_f1=q.f1,effect=100*(q.f1-p.f1),
                                   poisson_rmse=p.matrix_rmse,ps_rmse=q.matrix_rmse,
                                   rmse_change=q.matrix_rmse-p.matrix_rmse))
    h6=halfwidth(np.column_stack(list(vals.values())))
    for kb in (250,500):
        h3=halfwidth(np.column_stack([vals[kb,st] for st in STUDIES]))
        for i,st in enumerate(STUDIES):
            v=vals[kb,st]
            row=add_ci(dict(study=st,kb=kb,rng=261615+i),v,h3)
            row.update(six_low=v[0]-h6,six_high=v[0]+h6)
            prev=restrict(reported[(reported.group_mb==10)&(reported.contrast==cond)],st,kb)
            validate_ci(row,prev[['estimate','low','high']].to_numpy()[0])
            avg=[a for a in errors if a['study']==st and a['kb']==kb and a['seed']=='mean scores'][0]
            np.testing.assert_allclose(avg['effect'],row['effect'])
            row.update({k:avg[k] for k in ['poisson_f1','ps_f1','poisson_rmse','ps_rmse']})
            rows.append(row)
    data['total_effects']=pd.DataFrame(rows)
    data['seed_errors']=pd.DataFrame(errors)
    # Ensemble maps are scored before any averaging across evaluation chromosomes.
    q=read(T,'LocusConv_tuning/blocks.csv.gz')
    q=q[q.seed.isin(['fixed','mean3'])]
    comps=[('BlockShape_all',m) for m in ['BlockShape','Fit_all','Template','Off_all']]
    comps += [('BlockShape_120','Template'),('BlockShape_120','Fit_120')]
    names=sorted(set(n for ab in comps for n in ab))
    rng=np.random.default_rng(20261215); vals=[]; rows=[]
    for st in ('PP2','HeLa','H9'):
        z=q[(q.study==st)&q.model.isin(names)]
        assert not z.duplicated(['chrom','model','kb','block']).any()
        assert (z.groupby(['chrom','kb','block']).model.nunique()==len(names)).all()
        weights={}
        for c,sub in z.groupby('chrom',sort=True):
            n=(sub.block//4).nunique()
            weights[c]=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=N)])
        for kb in (250,500):
            draws=[]
            for c,sub in z[z.kb==kb].groupby('chrom',sort=True):
                v=sub.groupby([sub.block//4,'model'])[COLS].sum().unstack('model')
                v=v.reindex(columns=pd.MultiIndex.from_product([COLS,names])).to_numpy()
                cnt=(weights[c]@v).reshape(N+1,3,len(names),1)
                draws.append(f1(cnt)[:,:,0])
            mat=np.mean(draws,axis=0)
            for arm,control in comps:
                x,y=mat[:,names.index(arm)],mat[:,names.index(control)]
                vals.append(100*(x-y))
                rows.append(dict(study=st,kb=kb,arm=arm,control=control,arm_f1=x[0],control_f1=y[0]))
    v=np.column_stack(vals); sd=v[1:].std(axis=0,ddof=1)
    assert v.shape==(N+1,36) and (sd>0).all()
    c95=np.quantile(np.abs((v[1:]-v[0])/sd).max(axis=1),.95)
    table=pd.DataFrame(rows).assign(effect=v[0],low=v[0]-sd*c95,high=v[0]+sd*c95)
    ref=read(T,'LocusConv_tuning/intervals.csv')
    keys=['study','kb','arm','control']
    check=['effect','low','high']
    pd.testing.assert_frame_equal(table.set_index(keys)[check].sort_index(),
                                  ref.set_index(keys)[check].sort_index(),atol=1.e-8,rtol=1.e-8)
    data['tuning']=table
    return data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',required=True,type=Path,help='Directory containing both ZIP archives')
    parser.add_argument('--out',required=True,type=Path,help='Directory for the comparison tables')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Use Python without -O to enable input checks.')
    with ZipFile(args.submission/'Electronic_tables.zip') as E, ZipFile(args.submission/'Transfer_checks.zip') as T:
        tables=run(E,T)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,t in tables.items():
        p=args.out/(name+'.csv')
        if p.exists():
            pd.testing.assert_frame_equal(t,pd.read_csv(p),atol=1.e-8,rtol=1.e-8,check_dtype=False)
        else:
            t.to_csv(p,index=False,float_format='%.12g')
        print(name,len(t),'rows verified')
    print(tables['total_effects'].round(4).to_string(index=False))
    print(tables['h9_inputs'].round(4).to_string(index=False))

if __name__=='__main__':main()


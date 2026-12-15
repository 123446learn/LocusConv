"""Recompute matched-budget means, chromosome-pooled errors and 108 spatial contrasts."""
from pathlib import Path
import argparse
import itertools
import numpy as np
import pandas as pd

STUDIES = ['PP2','HeLa','H9']
KBS = [250,500]
ARMS = ['Off_all','BlockShape_all','Profiled_all','Poisson_all']
CONTROLS = ['Normal','Linear','Template','Fit_all']
REPS = 10000

def near(x,y):
    np.testing.assert_allclose(x,y,atol=2e-8,rtol=2e-8,equal_nan=True)

def check_means(root, out, counts):
    keys = ['study','chrom','model','seed','kb']
    scores = pd.read_csv(root/'scores.csv.gz')
    totals = counts.groupby(keys)[['tp','calls','truth']].sum()
    assert len(scores)==len(totals)
    check = scores.set_index(keys).loc[totals.index]
    near(totals,check[totals.columns])
    for v,n,d in [('precision',totals.tp,totals.calls),('recall',totals.tp,totals.truth),('f1',2*totals.tp,totals.calls+totals.truth)]:
        near(n/d,check[v])
    group = ['study','chrom','model','seed']
    dst = pd.read_csv(root/'distances.csv.gz').groupby(group)
    assert dst.kb.nunique().eq(37).all()
    near(dst.r.mean(),scores.groupby(group).distance_pcc.first())
    sel = scores[scores.seed.isin(['mean3','fixed'])]
    cells = ['study','model','kb']
    assert sel.groupby(cells).size().eq(4).all()
    means = sel.groupby(cells).mean(numeric_only=True)
    ref = pd.read_csv(root/'means.csv').set_index(cells).sort_index()
    assert means.index.equals(ref.index)
    near(means[ref.columns],ref)
    errs = pd.read_csv(root/'errors.csv.gz')
    errs = errs[errs.seed.isin(['mean3','fixed'])].copy()
    metrics = {'raw_cpm_rmse':'pairs','log1p_cpm_rmse':'pairs','balanced_rmse':'balanced_pairs'}
    assert errs.balanced_pairs.gt(0).all()
    for c,w in metrics.items():
        errs[c] = errs[c]**2 * errs[w]
    agg = errs.groupby(['study','model','chrom'])[['pairs','balanced_pairs',*metrics]].sum()
    for c,w in metrics.items():
        agg[c] = np.sqrt(agg[c]/agg[w])
    matched = agg.groupby(['study','model'])[list(metrics)].mean()
    combined = means.join(matched)
    nonpp = combined.query("study!='PP2'")
    near(nonpp.log1p_cpm_rmse,nonpp.matrix_rmse)
    combined.to_csv(out/'matched_means.csv')
    return means

def check_draws(root,out,counts,means):
    rng = np.random.default_rng(20261215)
    models = ARMS + CONTROLS
    draws = {}
    sel = counts[counts.seed.isin(['mean3','fixed']) & counts.model.isin(models)].copy()
    sel['hits'] = 2*sel.tp
    sel['den'] = sel.truth+sel.calls
    for study in STUDIES:
        data = sel[sel.study==study]
        for kb in KBS:
            for arm in models:
                draws[study,kb,arm] = np.zeros(REPS+1)
        assert data.chrom.nunique()==4
        for chrom,a in data.groupby('chrom',sort=True):
            pooled = a.groupby([a.block//4,'kb','model'])[['hits','den']].sum()
            groups = sorted(set(a.block//4))
            idx = pd.MultiIndex.from_product([groups,KBS,models])
            v = pooled.loc[idx].to_numpy().reshape(len(groups),-1)
            w = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=REPS)
            values = (np.vstack([np.ones(len(groups)),w]) @ v).reshape(REPS+1,len(KBS),len(models),2)
            assert (values[:,:,:,1]>0).all()
            ratios = values[:,:,:,0]/values[:,:,:,1]
            for k,kb in enumerate(KBS):
                for j,arm in enumerate(models):
                    draws[study,kb,arm] += ratios[:,k,j]/4
    for (st,kb,m),x in draws.items():
        near(x[0],means.loc[(st,m,kb),'f1'])
    for name,n in [('objective36',36),('baseline72',72)]:
        ref = pd.read_csv(root/f'intervals_{name}.csv')
        assert len(ref)==n
        for _,q in ref.groupby(['study','kb']):
            if n==36:
                assert {frozenset(r)for r in zip(q.arm,q.control)}=={frozenset(r)for r in itertools.combinations(ARMS,2)}
            else:
                assert set(zip(q.arm,q.control))==set(itertools.product(ARMS[1:],CONTROLS))
        delta = np.stack([100*(draws[r.study,r.kb,r.arm]-draws[r.study,r.kb,r.control]) for r in ref.itertuples()])
        se = np.std(delta[:,1:],axis=1,ddof=1)
        centered = (delta[:,1:] - delta[:,0,None])/se[:,None]
        cut = np.quantile(np.abs(centered).max(axis=0),.95)
        result = ref[['study','kb','arm','control']].copy()
        result['effect_pp'] = delta[:,0]
        result['spatial_se_pp'] = se
        result['critical_value'] = cut
        result['pointwise_low_pp'],result['pointwise_high_pp'] = np.quantile(delta[:,1:],[.025,.975],axis=1)
        result['simultaneous_low_pp'] = delta[:,0] - se*cut
        result['simultaneous_high_pp'] = delta[:,0] + se*cut
        for col in result.columns[4:]:
            near(result[col],ref[col])
        result.to_csv(out/f'{name}.csv',index=False)
        print('Verified',name,n,'contrasts')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    counts=pd.read_csv(args.tables/'blocks.csv.gz')
    means=check_means(args.tables,args.out,counts)
    check_draws(args.tables,args.out,counts,means)

"""Compute paired F1 and fixed-quota effects. Resample spatial groups, never fits or pixels."""
from pathlib import Path
import argparse,os,json,itertools
import numpy as np,pandas as pd
ROOT=Path(os.environ.get('CONTACT_STUDY',Path(__file__).resolve().parents[1]))
S=['s7','s17','s29']
MAIN=['Off','Full','Pair','End','PairNorm','EndNorm','RandPair','RandEnd','MSE','Poisson','Normal','Template','Linear','RepeatFull','RepeatOff']
C=[('Full',a) for a in MAIN if a!='Full']+[(a,'Off') for a in MAIN if a not in ('Full','Off')]+[
('Pair','End'),('PairNorm','EndNorm'),('RandPair','RandEnd'),('PairNorm','RandPair'),('EndNorm','RandEnd'),
('PairNorm','Pair'),('EndNorm','End'),('MSE','Poisson'),('Linear','Template'),('Linear','Normal'),('Template','Normal'),
('RepeatFull','RepeatOff'),('Linear','Pair'),('Linear','PairNorm'),('Linear','MSE'),('Linear','Poisson')]
def by_seed(df):
    var=df[df.seed.isin(S)].copy()
    fix=df[df.seed=='fixed']
    return pd.concat([var]+[fix.assign(seed=s) for s in S],ignore_index=True)
def macro(df,keys):
    return df.groupby(keys,as_index=False,sort=False).mean(numeric_only=True)
def pairing(d,vals):
    idx=['study','chrom','kb','seed']
    q=d.set_index(idx+['model'])[vals].unstack('model')
    out=[]
    for a,b in C:
        dx=q.xs(a,axis=1,level=1)-q.xs(b,axis=1,level=1)
        out.append(dx.reset_index().assign(first=a,second=b))
    return pd.concat(out,ignore_index=True)
def boot(df,ng,rng,B=10000):
    variates=['tp','calls','truth','budget_tp','budget_calls']
    a=[];details=[]
    for c,z in df.groupby('chrom',sort=True):
        z=z.assign(group=z.block//ng)
        v=z.groupby(['group','model','seed'])[variates].sum().unstack(['model','seed'])
        ordered=pd.MultiIndex.from_product([variates,MAIN,S])
        x=v.reindex(columns=ordered).values
        assert np.isfinite(x).all()
        weights=rng.multinomial(len(x),np.full(len(x),1/len(x)),size=B)
        n=np.vstack([np.ones(len(x)),weights])@x
        t,p,g,f,b=np.moveaxis(n.reshape(B+1,len(variates),len(MAIN),3),1,0)
        def ratio(x,y):
            return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0).mean(2)
        a.append(np.stack([ratio(2*t,g+p),ratio(f,g),ratio(2*f,g+b)],axis=2))
        details.append(dict(chrom=c,groups=len(x),blocks=z.block.nunique()))
    return np.mean(a,axis=0),details
def events_check(d):
    rows=[]
    for (st,c,seed,w),a in d[d.model.isin(['Full','RepeatFull','Off','RepeatOff'])].groupby(['study','chrom','seed','kb']):
        for m in ['Full','Off']:
            for typ in ['default','fixed']:
                f=a[a[typ]==1]
                sites=lambda k:set(f.loc[f.model==k,'bin25'])
                x=sites(m);y=sites('Repeat'+m)
                rows.append(dict(study=st,chrom=c,seed=seed,kb=w,model=m,call=typ,archived=len(x),rerun=len(y),removed=len(x-y),added=len(y-x)))
    return pd.DataFrame(rows)
def run(path,out,B):
    out.mkdir(parents=True,exist_ok=True)
    def save(x,k): x.to_csv(out/(k+'.csv'),index=False,float_format='%.12g')
    raw=pd.read_csv(path/'metrics.csv'); b=by_seed(pd.read_csv(path/'blocks.csv'))
    assert set(raw.model)==set(MAIN) and raw.shape[0]==22*(4*(len(MAIN)-2)+2)
    x=by_seed(raw); assert len(x)==11*2*len(S)*len(MAIN)
    assert (x.budget==x.budget_calls).all()
    check=b.groupby(['study','chrom','kb','model','seed'])[['tp','truth','calls','budget_tp','budget_calls']].sum()
    assert check.equals(x.set_index(check.index.names)[check.columns].sort_index())
    keys=['study','kb','model']
    scores=macro(x,keys);save(scores,'macro')
    save(macro(raw[raw.seed.isin(['mean3','fixed'])],keys),'mean_map')
    save(macro(x,keys+['chrom']),'chromosome')
    save(macro(x,keys+['seed']),'seed')
    count=x.groupby(keys+['seed'])[['tp','truth','calls','budget_tp','budget_calls']].sum().reset_index()
    save(count,'totals')
    avg=raw[raw.seed.isin(['mean3','fixed'])].groupby(keys)[['tp','truth','calls','budget_tp','budget_calls']].sum().reset_index()
    save(avg,'mean_map_totals')
    rmse=by_seed(pd.read_csv(path/'errors.csv'))
    ids=['study','chrom','seed','model']
    for col in ['raw_cpm_rmse','log1p_cpm_rmse','balanced_rmse']:
        rmse[col]=rmse[col]**2*rmse['balanced_pairs' if col=='balanced_rmse' else 'pairs']
    e=rmse.groupby(ids).sum(numeric_only=True).reset_index().drop(columns='block')
    for col in ['raw_cpm_rmse','log1p_cpm_rmse','balanced_rmse']:
        e[col]=np.sqrt(e[col]/e['balanced_pairs' if col=='balanced_rmse' else 'pairs'])
    save(e,'error_by_seed');save(macro(e,['study','model']),'error')
    assert np.allclose(e.log1p_cpm_rmse,x[x.kb==250].set_index(ids).loc[e.set_index(ids).index,'matrix_rmse'])
    a=pairing(x,['f1','precision','recall','fixed_budget_boundary_recall','budget_f1','shape','response_top20','response_spearman','response_rmse','distance_pcc','matrix_rmse','insulation_pcc'])
    save(a,'paired');save(macro(a,['study','kb','first','second','chrom']),'paired_chromosome')
    save(macro(a,['study','kb','first','second','seed']),'paired_seed')
    effects=[];groups=[]
    for (st,kb),v in b.groupby(['study','kb']):
        z=a[(a.study==st)&(a.kb==kb)]
        for ng in [4,1]:
            # Common draws for both scales within each study. Absolute bins define each cluster.
            seed=261213+ng*100+(st=='H9')
            vals,detail=boot(v,ng,np.random.default_rng(seed),B)
            groups.extend(dict(study=st,kb=kb,Mb=ng*2.5,**r) for r in detail)
            for first,second in C:
                delta=vals[:,MAIN.index(first)]-vals[:,MAIN.index(second)]
                for j,m in enumerate(['f1','fixed_budget_boundary_recall','budget_f1']):
                    one=z.loc[(z['first']==first)&(z.second==second)]
                    ch=one.groupby('chrom')[m].mean().values
                    assert np.isclose(ch.mean(),delta[0,j])
                    boots=delta[1:,j];n=np.isfinite(boots).sum()
                    lo,hi=np.nanquantile(boots,[.025,.975])
                    effects.append(dict(study=st,kb=kb,first=first,second=second,metric=m,Mb=ng*2.5,delta=ch.mean(),lo=lo,hi=hi,
                        n_valid=n,n_draws=B,rng=seed,positive_chr=(ch>0).sum(),n_chr=len(ch),min_leave_one=(ch.sum()-ch.max())/(len(ch)-1),
                        max_leave_one=(ch.sum()-ch.min())/(len(ch)-1)))
    eff=pd.DataFrame(effects);save(eff,'effects');save(pd.DataFrame(groups),'spatial_groups')
    save(events_check(pd.read_csv(path/'events.csv.gz')),'retrain_calls')
    print(scores[scores.kb==250][['study','model','f1','fixed_budget_boundary_recall','shape','response_rmse','distance_pcc']].round(4).to_string(index=False))
    print('Bootstrap completeness',eff.n_valid.min(),B,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'summaries')
    p.add_argument('--draws',type=int,default=10000)
    a=p.parse_args()
    run(a.in_dir,a.out,a.draws)

"""Retrospective support in four individual RPE libraries on fixed candidate lists."""
from pathlib import Path
import os,argparse,hashlib,json
import numpy as np,pandas as pd
from metrics import profiles,calls
ROOT=Path(os.environ.get('CONTACT_STUDY',Path(__file__).resolve().parents[1]))
METHODS=['Full','Off','Poisson','Linear','Template','Normal']
CONTRAST=[('Full',v) for v in METHODS[1:]]+[('Poisson','Off')]
COLS=['C1','C4','T1','T2']
SEED=26121345
DRAWS=20
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def J(p):return json.loads(p.read_text(encoding='utf8'))
def sample(ct,m,rng):
    if ct.sum()==m:return ct
    # Counts at each supported pair are categories in one finite population.
    return rng.multivariate_hypergeometric(ct,m,method='marginals')
def classify(a):
    a=a.copy()
    t=a.T1+a.T2;c=a.C1+a.C4
    for u in range(3):
        for v in range(3):a[f't{u}c{v}']=((t==u)&(c==v)).astype(int)
    a['both_t']=(t==2).astype(int);a['both_c']=(c==2).astype(int)
    a['gap']=(t-c)/2
    a['n']=1
    return a
def sites(p,out):
    e=pd.read_csv(p/'events.csv.gz')
    z=e[(e.study=='RPE')&e.model.isin(METHODS)&(e.fixed==1)].copy()
    z['seed']=z.seed.replace({'fixed':'mean3'})
    z=z[['kb','chrom','bin25','model','seed']].sort_values(['kb','chrom','model','seed','bin25'])
    assert (z[z.seed=='mean3'].groupby(['kb','chrom','model']).size().unstack().nunique(axis=1)==1).all()
    z.to_csv(out/'proposals.csv',index=False)
    return z
def evaluate(z,source,out):
    raw=[];counts=[];candidates=[];qc=[]
    for c,x in z.groupby('chrom',sort=True):
        nm=f'RPE_{c}.npz'
        with np.load(ROOT/'data/inputs'/nm) as a:
            valid=a['valid'];pp=a['pp']
            ok0=profiles(len(valid),pp,a['N'],valid)
            good={w:valid&np.isfinite(ok0[w]) for w in (10,20)}
        path=ROOT/'evaluation'/nm;assert sha(path)==J(path.parent/'RECORD.json')['files'][nm]
        with np.load(path) as a:
            assert np.array_equal(a['pp'],pp)
            data={k:a[k] for k in COLS}
        num=min(int(v.sum()) for v in data.values())
        counts.append(dict(chrom=c,matched=num,**{k:int(v.sum()) for k,v in data.items()}))
        for trial in range(DRAWS+1):
            rng=np.random.default_rng([SEED,int(c[3:]),trial])
            y={}
            for name,ct in data.items():
                obs=ct if trial==0 else sample(ct,num,rng)
                if trial>0:assert obs.sum()==num and np.all(obs<=ct) and obs.min()>=0
                curve=profiles(len(valid),pp,obs,valid)
                for w in (10,20):
                    assert np.isfinite(curve[w][good[w]]).all()
                    y[name,w]=calls(curve[w],good[w])
            for w in [10,20]:
                b=x[x.kb==25*w].copy()
                if trial:b=b[b.seed=='mean3'].copy()
                for key in COLS:b[key]=b.bin25.isin(y[key,w]).astype(int)
                b=classify(b)
                if trial==0:
                    candidates.append(b)
                    for a,d in [('T1','T2'),('C1','C4')]:
                        lhs,rhs=y[a,w],y[d,w]
                        qc.append(dict(chrom=c,kb=25*w,pair=a+'_'+d,primary=len(lhs),other=len(rhs),overlap=len(lhs&rhs),
                              f1=2*len(lhs&rhs)/(len(lhs)+len(rhs))))
                raw.append(b.drop(columns='bin25').groupby(['model','seed','kb','chrom'],as_index=False).sum().assign(draw=trial))
        print(c,num,flush=True)
    pd.DataFrame(counts).to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(qc).to_csv(out/'replicates.csv',index=False)
    pd.concat(candidates).to_csv(out/'support_by_site.csv',index=False)
    tab=pd.concat(raw,ignore_index=True);tab.to_csv(out/'support_by_chr.csv',index=False)
    summaries=tab.drop(columns='chrom').groupby(['kb','model','seed','draw'],as_index=False).sum()
    summaries['exclusive']=summaries.t2c0/summaries.n
    summaries['gap_mean']=summaries.gap/summaries.n
    assert np.allclose(summaries[[f't{i}c{j}' for i in range(3) for j in range(3)]].sum(1),summaries.n)
    summaries.to_csv(out/'support_by_draw.csv',index=False)
    full=summaries[(summaries.draw==0)&(summaries.seed=='mean3')]
    full.to_csv(out/'observed.csv',index=False)
    matched=summaries[summaries.draw>0].groupby(['kb','model'])[['exclusive','t2c0','gap_mean','both_t','both_c']].agg(['mean','min','max'])
    matched.columns=['_'.join(v) for v in matched.columns]
    matched.reset_index().to_csv(out/'matched.csv',index=False)
    print(full.query('kb==250')[['model','n','both_t','both_c','t2c0','exclusive','gap_mean']].round(4).to_string(index=False))
    return pd.concat(candidates)
def bootstrap(sites,out):
    stats=[];B=10000
    d=sites[sites.seed=='mean3'].copy()
    names=['n','t2c0','gap','both_t','both_c']
    for (kb,x) in d.groupby('kb'):
        for g in [1,4]:
            totals=0
            for c,v in x.groupby('chrom'):
                rng=np.random.default_rng([SEED+1,int(c[3:]),g])
                with np.load(ROOT/'data/inputs'/f'RPE_{c}.npz') as z:
                    labels=np.unique(z['pp'][:,0]//(100*g))
                t=v.assign(group=v.bin25//(100*g)).groupby(['group','model'])[names].sum().unstack('model')
                t=t.reindex(index=labels,columns=pd.MultiIndex.from_product([names,METHODS])).fillna(0)
                w=rng.multinomial(len(labels),np.full(len(labels),1./len(labels)),size=B)
                totals=totals+np.vstack([np.ones(len(labels)),w])@t.to_numpy()
            vals=totals.reshape(B+1,len(names),len(METHODS));prop=vals[:,1:,:]/vals[:,:1,:]
            assert np.isfinite(prop).all()
            for a,b in CONTRAST:
                for j,key in enumerate(names[1:]):
                    eff=prop[:,j,METHODS.index(a)]-prop[:,j,METHODS.index(b)]
                    l,h=np.quantile(eff[1:],[.025,.975])
                    stats.append(dict(kb=kb,Mb=2.5*g,first=a,second=b,metric=key,estimate=eff[0],lo=l,hi=h,n=B))
    pd.DataFrame(stats).to_csv(out/'effects.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'libraries')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    z=sites(a.in_dir,a.out)
    detail=evaluate(z,a.in_dir,a.out)
    bootstrap(detail,a.out)

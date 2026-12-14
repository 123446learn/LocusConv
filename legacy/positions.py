"""Describe distances to recorded control minima. No reranking or altered thresholds."""
import argparse
from pathlib import Path
import pandas as pd,numpy as np
from libraries import ROOT,METHODS,COLS
from metrics import profiles,calls
def nearest(a,choices):
    return {v:min([abs(t-v) for t in choices if t//100==v//100]+[999]) for v in a}
def check(libs,d,out):
    tab=pd.read_csv(libs/'support_by_site.csv')
    tb=[]
    for c in sorted(tab.chrom.unique()):
        name=f'RPE_{c}.npz'
        with np.load(ROOT/'data/inputs'/name) as z:
            pp=z['pp'];valid=z['valid'];N=z['N']
        with np.load(ROOT/'evaluation'/name) as z:
            maps={k:z[k] for k in COLS}
        ys={k:profiles(len(valid),pp,x,valid) for k,x in dict(C5=N,**maps).items()}
        for w in (10,20):
            mask=valid&np.isfinite(ys['C5'][w])
            a=tab[(tab.chrom==c)&(tab.kb==w*25)].copy()
            g=d[(d.study=='RPE')&(d.chrom==c)&(d.kb==w*25)&(d.model=='Full')&(d.seed=='mean3')]
            true=set(g.loc[g.truth==1,'bin25'])
            a['average_ref']=a.bin25.isin(true).astype(int)
            for key,y in ys.items():
                positions=calls(y[w],mask)
                dist=nearest(a.bin25.unique(),positions)
                a[key+'_distance']=a.bin25.map(dist)
                if key!='C5':assert (a[key]==(a[key+'_distance']==0)).all()
            tb.append(a)
    x=pd.concat(tb,ignore_index=True)
    x.to_csv(out/'positions.csv',index=False)
    a=[]
    for keys,v in x.groupby(['kb','seed','model']):
        for n in [2,3]:
            cols=['C1_distance','C4_distance','C5_distance'][:n]
            for r in (0,1,2):
                support=(v[cols].min(axis=1)>r)&(v.T1==1)&(v.T2==1)
                a.append(dict(kb=keys[0],seed=keys[1],model=keys[2],controls=n,radius=25*r,n=len(v),supported=support.sum(),also_average=(support&(v.average_ref==1)).sum()))
    u=pd.DataFrame(a)
    u.to_csv(out/'proximity.csv',index=False)
    print(u.query('kb==250 and seed=="mean3" and controls==3').pivot(index='model',columns='radius',values='supported'))
def partition(d,out):
    stats=[];values=[]
    for (study,c,w),v in d.groupby(['study','chrom','kb']):
        q=v[(v.model=='Full')&(v.seed=='mean3')]
        truth=set(q.loc[q.truth==1,'bin25']);normal=set(q.loc[q.normal==1,'bin25'])
        dist=nearest(truth,normal)
        for g in (0,1,2):
            loc={x for x in truth if min(dist[x],2)==g}
            stats.append(dict(study=study,chrom=c,kb=w,group=g,n=len(loc)))
            for (m,sd),a in v.groupby(['model','seed']):
                assert set(a.loc[a.truth==1,'bin25'])==truth
                y=set(a.loc[a.default==1,'bin25']);z=set(a.loc[a.fixed==1,'bin25'])
                values.append(dict(study=study,chrom=c,kb=w,model=m,seed=sd,group=g,ref=len(loc),truth=len(truth),calls=len(y),hits=len(loc&y),
                     hit_fixed=len(loc&z),f1_part=2*len(loc&y)/(len(truth)+len(y))))
    r=pd.DataFrame(stats)
    r.to_csv(out/'strata.csv',index=False)
    x=pd.DataFrame(values)
    x.to_csv(out/'strata_model.csv',index=False)
    ss=['study','kb','group','model']
    z=x[x.seed!='mean3'].groupby(ss+['chrom'],as_index=False).mean(numeric_only=True)
    f=z.groupby(ss,as_index=False)[['ref','hits','hit_fixed']].sum().merge(z.groupby(ss,as_index=False)[['f1_part']].mean(),on=ss)
    f['recall']=f.hits/f.ref
    f.to_csv(out/'components.csv',index=False)
    print(f[(f.kb==250)&(f.model=='Full')].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=ROOT/'results')
    p.add_argument('--libraries',type=Path,default=ROOT/'libraries')
    p.add_argument('--out',type=Path,default=ROOT/'positions')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.in_dir/'events.csv.gz')
    check(a.libraries,d,a.out);partition(d,a.out)

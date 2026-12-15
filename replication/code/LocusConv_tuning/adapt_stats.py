"""Verify the LocusConv adaptation results and recompute simultaneous intervals offline."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
P=Path(__file__).resolve().parent
def verify(a,b):
 pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),check_dtype=False,rtol=1.e-8,atol=1.e-9)
def save(t,name):
 f=P/(name+'.csv')
 if f.exists():verify(t,pd.read_csv(f))
 else:t.to_csv(f,index=False)
def run(byseed=False):
 suffix='_per_seed' if byseed else ''
 y=pd.read_csv(P/'scores.csv.gz');u=pd.read_csv(P/'blocks.csv.gz');v=pd.read_csv(P/'distances.csv.gz')
 ids=['study','chrom','model','seed','kb']
 assert not y.duplicated(ids).any() and len(y)==12*(76+24)
 a=u.groupby(ids)[['tp','calls','truth']].sum().sort_index()
 z=y.set_index(ids).sort_index();assert (a.index==z.index).all()
 np.testing.assert_array_equal(a,z[a.columns]);np.testing.assert_allclose(2*a.tp/(a.calls+a.truth),z.f1,atol=1.e-11)
 assert (u.groupby(['study','chrom','kb','block']).truth.nunique()==1).all()
 assert (y.groupby(['study','chrom','kb'])[['n_pairs','truth','blocks']].nunique()==1).all().all()
 assert (v.groupby(ids[:-1]).kb.nunique()==37).all()
 r=v.groupby(ids[:-1]).r.mean();w=y.set_index(ids[:-1]).distance_pcc
 np.testing.assert_allclose(r.loc[w.index],w,atol=1.e-9)
 if byseed:
  y=y[y.seed!='mean3'];u=u[u.seed!='mean3']
 else:
  y=y[y.seed.isin(['mean3','fixed'])];u=u[u.seed.isin(['mean3','fixed'])]
 avg=y.groupby(['study','model','kb'],as_index=False).mean(numeric_only=True)
 save(avg,'means'+suffix)
 pairs=[('BlockShape_all','BlockShape'),('BlockShape_all','Fit_all'),('BlockShape_all','Template'),('BlockShape_all','Off_all'),('BlockShape_120','Template'),('BlockShape_120','Fit_120')]
 cols=sorted(set(sum([list(x)for x in pairs],[])))
 rng=np.random.default_rng(20261215);levels=[];stats=[];R=10000
 for st in ['PP2','HeLa','H9']:
  u0=u[u.study==st];dx={}
  for c,f in u0.groupby('chrom',sort=True):
   n=(f.block//4).nunique()
   dx[c]=np.vstack([np.ones(n),rng.multinomial(n,[1/n]*n,size=R)])
  for kb in [250,500]:
   v0=[]
   for c,f in u0[u0.kb==kb].groupby('chrom',sort=True):
    z0=[]
    for seed in (['s7','s17','s29'] if byseed else ['mean3']):
     f0=f[f.seed.isin([seed,'fixed'])]
     t=f0.groupby([f0.block//4,'model'])[['tp','calls','truth']].sum().unstack('model')
     b=t.reindex(columns=pd.MultiIndex.from_product([['tp','calls','truth'],cols])).to_numpy()
     tp,n,k=(dx[c]@b).reshape(R+1,3,len(cols)).transpose(1,0,2)
     z0.append(2*tp/(n+k))
    v0.append(np.mean(z0,axis=0))
   Z=np.mean(v0,axis=0);orig=avg[(avg.study==st)&(avg.kb==kb)].set_index('model').loc[cols].f1
   np.testing.assert_allclose(Z[0],orig,atol=1.e-11)
   for l,h in pairs:
    v=100*(Z[:,cols.index(l)]-Z[:,cols.index(h)])
    stats.append(v);levels.append(dict(study=st,kb=kb,arm=l,control=h,effect=v[0]))
 x=np.stack(stats,axis=1);sd=x[1:].std(0,ddof=1)
 assert x.shape==(10001,36)and np.all(sd>0) and np.isfinite(x).all()
 k=np.quantile(np.max(abs((x[1:]-x[0])/sd),axis=1),.95)
 cc=pd.DataFrame(levels);cc['sd']=sd;cc['multiplier']=k;cc['low']=x[0]-sd*k;cc['high']=x[0]+sd*k
 save(cc,'intervals'+suffix)
 print('Verified',len(z),'score rows,',len(u),'selected block rows;',len(cc),'contrasts, critical value',round(k,4))
 print(avg.query('kb==250').pivot(index='model',columns='study',values='f1').round(4))
if __name__=='__main__':run();run(True)

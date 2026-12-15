"""Additional RPE contrasts. Use the same matched spatial resampling as the main study."""
from pathlib import Path
import os,sys
import numpy as np,pandas as pd
src=Path(__file__).resolve().parent
sys.path.insert(0,os.environ.get('LOCUS_LEGACY',str(src.parent/'legacy')))
import analyse
ARMS=['Structure','Pairs','Permuted','Equal','NB','NBhalf','NBdouble']
DRAWS=10000
def estimate(folder):
 rows=[];details=[]
 a=pd.read_csv(folder/'blocks.csv').query("seed!='mean3'")
 raw=pd.read_csv(folder/'scores.csv').query("seed!='mean3'")
 keys=['study','chrom','seed','kb','model']
 sums=a.groupby(keys)[['tp','calls','truth','budget_tp','budget_calls']].sum()
 pd.testing.assert_frame_equal(sums,raw.set_index(keys)[sums.columns].sort_index(),check_dtype=False)
 assert set(a.seed)==set(analyse.S) and set(a.model)==set(ARMS)
 assert len(sums)==252 and not a.duplicated(keys+['block']).any()
 assert a.groupby(['study','chrom','kb','block']).truth.nunique().eq(1).all()
 original=analyse.MAIN
 try:
  analyse.MAIN=ARMS
  for st in ['RPE']:
   for ng in [4,1]:
    seed=261213+100*ng+int(st=='H9')
    for kb in [250,500]:
     data=a[(a.study==st)&(a.kb==kb)]
     x,info=analyse.boot(data,ng,np.random.default_rng(seed),DRAWS)
     if kb==250:details.extend([dict(study=st,group_mb=2.5*ng,**i)for i in info])
     check=raw[(raw.study==st)&(raw.kb==kb)].groupby('model').f1.mean().loc[ARMS].values
     np.testing.assert_allclose(x[0,:,0],check,rtol=0,atol=1e-10)
     comp=[(1,0),(1,2),(3,1),(5,4),(6,4),(4,0)]
     v=np.column_stack([x[:,i,0]-x[:,k,0]for i,k in comp])*100
     assert np.isfinite(v).all()
     l,h=np.quantile(v[1:], [.025,.975],axis=0)
     critical=np.quantile(abs(v[1:]-v[0]).max(axis=1),.95)
     for j,(u,w) in enumerate(comp):
      est=v[0,j]
      rows.append(dict(study=st,kb=kb,group_mb=2.5*ng,contrast=ARMS[u]+'-'+ARMS[w],first=ARMS[u],second=ARMS[w],
       delta_pp=est,pointwise_low=l[j],pointwise_high=h[j],simultaneous_low=est-critical,simultaneous_high=est+critical,
       family_size=len(comp),replicates=DRAWS,bootstrap_seed=seed))
 finally:analyse.MAIN=original
 return pd.DataFrame(rows),pd.DataFrame(details)
def main(folder):
 z,g=estimate(folder)
 for tab,name in [(z,'intervals.csv'),(g,'groups.csv')]:
  p=folder/name
  if p.exists():
   pd.testing.assert_frame_equal(tab,pd.read_csv(p),check_dtype=False,atol=1e-9,rtol=0)
   print('Matched',name)
  else:tab.to_csv(p,index=False,float_format='%.12g',lineterminator='\n')
 print(z[['study','kb','group_mb','contrast','delta_pp','pointwise_low','pointwise_high','simultaneous_low','simultaneous_high']].round(4).to_string(index=False))
if __name__=='__main__':main(Path(os.environ.get('CHECK_DIR',src/'strict')))

"""Recalculate the H9 fixed-list budget series, including spatial uncertainty."""
from pathlib import Path
import numpy as np,pandas as pd,os,json,itertools
import concurrent.futures as cf
D=Path(os.getenv('TRANSFER_DIR',Path(__file__).parent))
levels=['0','10','40','100','200','400','All']
def level(k):
 return '0' if k=='Z' else '10' if k[0]=='P' else '40' if k[0]=='Q' else 'All' if k=='ALL' else k[1:]
def save(df,n):
 f=D/(n+'.csv')
 if f.is_file():pd.testing.assert_frame_equal(pd.read_csv(f,dtype={'amount':str}),df.reset_index(drop=True),check_dtype=False,rtol=1.e-7,atol=1.e-9)
 else:df.to_csv(f,index=False)
def run(kb,ng,blocks,mean):
 seed=285516+ng*1000+kb;rng=np.random.default_rng(seed)
 m=blocks.query('kb==@kb and (model=="Linear" or model=="LinearLocal" or model=="Spatial" or model=="Neighbors") and seed!="mean3"')
 rows=[];ref=[];vkeys=['tp','calls','truth'];acc={}
 for c,g in m.groupby('chrom'):
  x=g.assign(g=g.block//ng).groupby(['g','model','panel','seed'])[vkeys].sum()
  n=x.reset_index().g.nunique()
  w=rng.multinomial(n,np.full(n,1/n),size=10000);w=np.vstack([np.ones(n),w])
  for (a,method),z in g.groupby(['amount','model']):
   y=x.xs(method,level='model').unstack(['panel','seed'])
   y=y.loc[:,[level(k)==a for v,k,s in y.columns]]
   assert not y.isna().any().any()
   cnt=(w@y.to_numpy()).reshape(len(w),3,-1)
   t,p,r=cnt[:,0],cnt[:,1],cnt[:,2]
   vals=np.mean(2*t/(p+r),axis=1)
   assert np.isfinite(vals).all()
   key=(a,method);acc.setdefault(key,[]).append(vals)
 for k,v in acc.items():
  assert len(v)==5
  acc[k]=np.stack(v).mean(0)
  assert abs(acc[k][0]-mean.loc[(k[0],k[1],kb),'f1'])<1.e-10,k
 diffs=[]
 for a in levels[1:]:
  for method,other,h,name in [('LinearLocal','Linear','0','Regression adapter vs normal regression'),('Spatial','Neighbors',a,'Adding RPE to template')]:
   diffs.append(acc[a,method]-acc[h,other]);ref.append((a,name))
 diffs.append(acc['All','LinearLocal']-acc['10','LinearLocal']);ref.append(('All','Regression adapter vs 10 Mb'))
 z=np.stack(diffs,axis=1)*100
 crit=np.quantile(abs(z[1:]-z[0]).max(1),.95)
 for j,(a,n) in enumerate(ref):
  v=z[0,j];l,h=np.quantile(z[1:,j],[.025,.975])
  rows.append(dict(kb=kb,group_mb=ng*2.5,amount=a,contrast=n,estimate=v,lo=l,hi=h,sim_low=v-crit,sim_high=v+crit,family=len(ref),seed=seed,draws=10000))
 return rows
def calc():
 sc=pd.read_csv(D/'scores.csv.gz',dtype={'panel':str});blocks=pd.read_csv(D/'counts.csv.gz',dtype={'panel':str})
 for a in [sc,blocks]:a['amount']=a.panel.map(level)
 idx=['panel','chrom','seed','model','kb'];names=['tp','truth','calls','budget_tp','budget_calls']
 x=blocks.groupby(idx)[names].sum();pd.testing.assert_frame_equal(x,sc.set_index(idx)[names].sort_index(),check_dtype=False)
 assert np.allclose(sc.f1,2*sc.tp/(sc.truth+sc.calls))
 assert not blocks.duplicated(idx+['block']).any()
 assert (blocks.groupby(['chrom','kb','block']).truth.nunique()==1).all()
 assert len(sc)==6460
 raw=sc.query("seed!='mean3'");sel=['amount','model','kb']
 mean=raw.groupby(sel).mean(numeric_only=True)
 save(mean.reset_index(),'summary')
 save(raw.groupby(sel+['chrom']).mean(numeric_only=True).reset_index(),'by_chrom')
 save(raw.groupby(sel+['seed']).mean(numeric_only=True).reset_index(),'by_seed')
 print(mean.reset_index().query("kb==250 and model in ['Linear','LinearLocal','Spatial','Neighbors']")[['amount','model','f1','shape','response_rmse','response_top20']].round(5).to_string(index=False))
 with cf.ThreadPoolExecutor(max_workers=4)as pool:
  jobs=[pool.submit(run,k,g,blocks,mean)for k,g in itertools.product([250,500],[4,1])]
  r=pd.DataFrame([row for j in jobs for row in j.result()])
 save(r,'effects')
 print(r.query("group_mb==10 and kb==250").round(4).to_string(index=False))
if __name__=='__main__':calc()

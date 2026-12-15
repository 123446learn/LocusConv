"""Direct comparison of a Poisson projection and an independent log-domain transport solve."""
from pathlib import Path
import io,sys,zipfile
import numpy as np,pandas as pd
from scipy.special import rel_entr,logsumexp
O=Path(__file__).resolve().parent
def poisson(y,m):
 return np.sum(rel_entr(y,m)-y+m)
def plan(y,c):
 lr=np.log(y.sum(1)/y.sum());lc=np.log(y.sum(0)/y.sum())
 b=np.zeros(c.shape[1])
 for _ in range(5000):
  a=lr-logsumexp(b[None,:]-c,axis=1)
  b=lc-logsumexp(a[:,None]-c,axis=0)
  z=np.exp(a[:,None]+b[None,:]-c)
  if abs(z.sum(1)-np.exp(lr)).max()<2e-15:return z
 raise RuntimeError
def check(y,m,**meta):
 assert (m>0).all()and(y>=0).all()and(y.sum(1)>0).all()and(y.sum(0)>0).all()
 t=y.sum();u=m.copy()
 for _ in range(5000):
  u*=y.sum(1)[:,None]/u.sum(1)[:,None];u*=y.sum(0)/u.sum(0)
  if np.max(abs(u.sum(1)/y.sum(1)-1))<5.e-15:break
 v=m*(t/m.sum());c=-np.log(m);P=plan(y,c)
 a=np.linspace(-.8,1.2,len(m));b=np.linspace(.4,-.1,m.shape[1])
 Q=plan(y,c+a[:,None]+b[None,:])
 err=dict(projection=abs(P-u/t).max(),shift=abs(P-Q).max(),
          KL_identity=abs(poisson(y,u)/t-rel_entr(y/t,P).sum()),
          split=abs(poisson(y,m)-poisson(y,u)-poisson(u,v)-poisson(v,m))/t)
 assert max(err.values())<1e-11
 return dict(**meta,total=t,pair_per_record=poisson(y,u)/t,plan_KL=rel_entr(y/t,P).sum(),**err)
def main(f):
 rows=[check(np.array([[6.,2.,1.],[1.,5.,2.]]),np.array([[4.,6.,2.],[2.,1.,5.]]),month=0,model='example',exposure='toy')]
 with zipfile.ZipFile(f)as z:
  for j in range(7,13):
   y=pd.read_csv(io.BytesIO(z.read(f'extensions/flight_inputs/month_{j:02}.csv')),index_col=0).to_numpy(float)
   df=pd.read_csv(io.BytesIO(z.read(f'extensions/flights/forecast_{j:02}.csv')))
   for (scale,model),s in df.groupby(['exposure','model']):
    m=s.pivot(index='origin_index',columns='dest_index',values='prediction').to_numpy()
    assert y.shape==m.shape==(3,21)
    rows.append(check(y,m,month=j,model=model,exposure=scale))
 tab=pd.DataFrame(rows);tab.to_csv(O/'transport.csv',index=False)
 print(len(tab),tab.iloc[:,-4:].max().to_dict())
if __name__=='__main__':main(sys.argv[1])

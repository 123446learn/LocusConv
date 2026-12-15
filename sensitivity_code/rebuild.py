"""Rebuild normal-channel inputs from C5 counts. Use the frozen feature transforms."""
from pathlib import Path
import sys,os
O=Path(__file__).resolve().parent
A=Path(os.environ.get('C5_ROOT',O.parents[3]))
D=Path(os.environ.get('C5_CODE',O/'preprocessing' if (O/'preprocessing').exists()else A/'release/nipbl_matrix_v1'))
sys.path[:0]=[os.environ['LOCUS_LEGACY'],str(D)]
import numpy as np
from study import normal,sha,J,COHORTS,write
from profiles import compute as coarse_profile,features as profile_features
from features import FoldData
cfg=J(D/'preprocessing/fold1.json')
DEPTH=239823346
H9=14332183
def read(c):
 assert c in COHORTS['RPE']
 f=A/f'reference/near_far_benchmark_v1/raw/counts/GSM5858323_{c}.npz'
 info=J(f.with_suffix('.json'));assert sha(f)==info['sha256']
 with np.load(f)as z:
  i,j=z['i'].astype('i'),z['j'].astype('i')
  v=z['norm_valid'].copy();v[(np.arange(len(v))+1)*25000>int(z['length'])]=False
  assert (i<=j).all()
  return (i,j,z['count'].astype('int64'),v),sha(f)
def make_input(c,old,raw,seed):
 i,j,count,v=raw;n=len(v);nn=(n+3)//4*4
 if seed is None:
  used=count;den=DEPTH
 else:
  used=np.random.default_rng([20261215,seed,int(c[3:])]).binomial(count,H9/DEPTH);den=H9
 a=np.zeros((n,n),'f');q=used.astype('f')*np.float32(1.e6/den);a[i,j]=q;a[j,i]=q
 node=old['node'].copy();assert len(node)==n
 coarse=np.zeros((nn//4,nn//4),'f')
 vp=np.r_[0,np.cumsum(v)]
 for st in range(0,nn,512):
  end=min(n,st+512);ix=np.arange(st,end);r=ix-st
  chunk=a[st:end]*v[None,:]
  prefix=np.pad(np.cumsum(chunk,axis=1,dtype='f'),((0,0),(1,0)))
  vals=[]
  for lo,hi in zip([2,4,10,20,40,80,200,800],[4,10,20,40,80,200,800,n]):
   l1=np.maximum(0,ix-hi+1);r1=np.maximum(0,ix-lo+1);l2=np.minimum(n,ix+lo);r2=np.minimum(n,ix+hi)
   s=prefix[r,r1]-prefix[r,l1]+prefix[r,r2]-prefix[r,l2]
   nc=vp[r1]-vp[l1]+vp[r2]-vp[l2];vals.append(np.log1p(s/np.maximum(nc,1)))
  node[st:end,72:]=np.stack(vals,axis=1)
  pad=np.pad(chunk*v[st:end,None],((0,(-end)%4),(0,nn-n)))
  coarse[st//4:(end+3)//4]=pad.reshape(-1,4,nn//4,4).sum(axis=(1,3))
 np.fill_diagonal(coarse,0)
 # Restrict the 100 kb profile branch to its 3-core at low depth.
 vv=v.copy();removed=0
 if seed is not None:
  good=np.pad(v,(0,nn-n)).reshape(-1,4).all(1)
  adj=coarse>0;idx=np.arange(len(adj)-1);adj[idx,idx+1]=False;adj[idx+1,idx]=False
  while True:
   bad=good & ((adj & good[None,:]).sum(1)<3)
   if not bad.any():break
   removed+=int(bad.sum());good[bad]=False
  vv&=np.repeat(good,4)[:n]
 prof=coarse_profile(coarse,vv,c)
 data=FoldData();data.arrays={'x':{'normal':a}};data.node={'x':node};data.protein={'x':node[:,60:66]}
 data.e0=np.exp(np.interp(np.log1p(np.arange(n)),cfg['distance']['knots'],np.log(np.array(cfg['distance']['normal'])+1e-8))).astype('f')
 pp=old['pp'];av=prof['valid'][pp[:,0]//4]&prof['valid'][pp[:,1]//4]
 x=np.empty_like(old['x'])
 for b in range(0,len(pp),32768):
  sl=slice(b,b+32768);p=pp[sl]
  y=data.features('x',p);e=profile_features(prof,p)
  for arr,k in [(y,'core'),(e,'profile')]:
   arr-=np.asarray(cfg[k+'_scaler']['mean']);arr/=np.asarray(cfg[k+'_scaler']['scale'])
  e[~av[sl]]=0
  x[sl,:266]=y;x[sl,266:]=e
 assert np.isfinite(x).all()
 new=dict(pp=pp,valid=old['valid'],N=a[pp[:,0],pp[:,1]].astype(float),av=av,x=x,node=node)
 return new,dict(chrom=c,draw=seed,raw=int(count.sum()),retained=int(used.sum()),removed_coarse=removed,available=int(av.sum()))
def verify(c):
 z=normal('RPE',c);raw,h=read(c);x,meta=make_input(c,z,raw,None)
 delta={f:float(abs(x[f].astype('d')-z[f]).max())for f in z}
 print(c,delta,flush=True)
 if delta['x']>1e-5:
  a=abs(x['x']-z['x']).max(0)
  print([(int(i),float(a[i]))for i in np.where(a>1e-5)[0][:16]])
 assert max(delta.values())<1e-5
 return dict(**meta,source=h,maxdelta=delta)
if __name__=='__main__':write(O/'rebuild.json',[verify(c)for c in ['chr22','chr1','chr21','chr17','chr12','chr15']])

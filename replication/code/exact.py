"""Verify support, mixed differences, a nonzero 240-row minor mod 3, and finite changes."""
from pathlib import Path
import numpy as np,json,os
def verify():
 i,j=np.triu_indices(100,2);m=j-i<=38;i=i[m];j=j[m]
 assert len(i)==2960
 A=np.array([(i==u)|(j==u)for u in range(100)],np.int64)
 def window(w):
  return np.array([(i<=c)&(i>c-w)&(j>=c)&(j<c+w)for c in range(w,100-w)],np.int64)
 S=np.vstack([A,window(10),window(20)])
 assert S.shape==(240,2960)
 ix={(l,r):h for h,(l,r)in enumerate(zip(i,j))}
 for w in (10,20):
  for u in range(100-w):
   v=u+w-1
   mix=S[:,ix[u,v]]-S[:,ix[u+1,v]]-S[:,ix[u,v+1]]+S[:,ix[u+1,v+1]]
   exp=np.zeros(240,int)
   for c in (u,u+w):
    if w<=c<100-w:exp[(100 if w==10 else 180)+c-w]=1
   if w==20:exp[100+u]=-1
   assert np.array_equal(mix,exp)
 # Nonzero integer minor. A determinant nonzero modulo 3 is nonzero over the reals.
 h=S.copy();piv=[];det=1
 for row in range(240):
  k=np.flatnonzero(h[row])[0];a=int(h[row,k]);piv.append(int(k));det=(a*det)%3
  for t in np.flatnonzero(h[row+1:,k])+row+1:
   h[t]=(h[t]-a*h[t,k]*h[row])%3
 assert len(set(piv))==240 and det in [1,2]
 rng=np.random.default_rng(1226);q=rng.lognormal(0,.56,size=2960)
 for _ in range(240):q/=np.sqrt((A@q)[i]*(A@q)[j])
 assert np.max(abs(A@q-1))<1e-12
 X=[window(w).astype(float) for w in (10,20)]
 F=np.vstack([A]+[(x/(x@q)[:,None])[1:]-(x/(x@q)[:,None])[0]for x in X])
 assert len(F)==238
 Z=np.linalg.qr(F.T,mode='reduced')[0]
 dh=rng.normal(size=(2960,24));dh-=Z@(Z.T@dh)
 dh*=.4/np.max(abs(dh)/q[:,None],axis=0)
 v=q[:,None]+dh;assert v.min()>0
 errors=[]
 for x in X:
  t=np.log2(x@v)-np.log2(x@q)[:,None]
  errors.append(float(abs(t-t.mean(0)).max()))
 assert max(errors)<1.e-11 and abs(A@v-1).max()<1.e-11
 return dict(pairs=len(i),rows=len(S),zero_based_pivot_columns=piv,determinant_mod_3=det,centered_constraints=len(F),exact_dimension=2960-len(F),mixed_differences=170,examples=dh.shape[1],endpoint_error=float(abs(A@v-1).max()),profile_errors=errors)
if __name__=='__main__':
 dst=Path(os.environ.get('TRANSFER_DIR','.'))
 r=verify();print({k:v for k,v in r.items()if k!='zero_based_pivot_columns'})
 p=dst/'exact.json'
 if not p.exists():p.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
 else:assert json.loads(p.read_bytes())['zero_based_pivot_columns']==r['zero_based_pivot_columns']

"""Original H9 readout on locked nested allocations. Evaluate only once the complete grid is sealed."""
from roster_h9 import *
from readout_h9 import ref,FIELDS
import concurrent.futures as cf,subprocess
def load(k,t):
 lock=J(ROOT/'LOCK.json');assert len(lock['locks'])==15
 d=ROOT/'fit'/k/t;p=d/'lock.json';verify(p,lock['locks'][k+'_'+t])
 r=J(p);assert r['end']<lock['time'];verify(d/'pred.npz',r['pred'])
 pp,v,bs,N,T,_=base(k);m={}
 with np.load(d/'pred.npz') as z:
  for a in z.files:m[tuple(a.split('_'))]=z[a].astype('d')
 for name in HEADS:m[name,'mean3']=np.mean([m[name,s] for s in seeds[:3]],axis=0)
 assert len(m)==32 and all(len(a)==len(pp) for a in m.values())
 return pp,v,N,bs,m
def one(c,t):
 dest=ROOT/'scores'/f'{c}_{t}';dest.mkdir(parents=True,exist_ok=True)
 ref.allmaps=lambda k:load(k,t)
 a=ref.one(c);checks={}
 for h,df in zip(FIELDS,a):
  df.insert(0,'panel','B'+t);p=dest/(h+'.csv.gz')
  df.to_csv(p,index=False,compression=dict(method='gzip',compresslevel=2,mtime=0))
  checks[p.name]=sha(p)
 assert len(a[0])==64
 put(dest/'done.json',dict(lock=sha(ROOT/'LOCK.json'),hashes=checks,program=sha(Path(__file__))))
 print(c,t,flush=True)
def worker(c):
 for t in amounts:one(c,t)
if __name__=='__main__':
 if len(sys.argv)>1:worker(sys.argv[1])
 else:
  with cf.ThreadPoolExecutor(max_workers=5)as pool:
   futures=[pool.submit(subprocess.run,[sys.executable,'-B',str(Path(__file__).resolve()),c],check=True)for c in HC]
   for v in futures:v.result()

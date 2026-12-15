from extension import *
from metrics import profiles
from linear import average
import concurrent.futures as cf
import os
M=Path(os.environ.get('MATCHED_SOURCE',D.parent.parent/'R16/extension/matched'))
lock=J(M/'LOCK.json')
studies=['PP2','HeLa','H9']
budgets={'10':4,'30':12,'120':48,'all':9999}
def roster(st,c):
 ls={j:np.random.default_rng(20261215+int(j[3:])).permutation(blocks(st,j)).tolist()for j in CH if c!=j}
 return [(j,int(v[i]))for i in range(max(map(len,ls.values())))for j,v in ls.items() if i<len(v)]
def blocks(st,c):
 with np.load(M/f'{st}_{c}_input.npz')as z:return np.unique(z['pp'][:,0]//100)
def cache(task):
 st,c=task;name=st+'_'+c;out=D/'normal'/f'{name}.npz';rec=out.with_suffix('.json')
 if rec.exists():
  a=J(rec);assert a['out']==sha(out);return a
 z,_,_=inputs(st,c)
 f=M/f'{name}_input.npz';assert sha(f)==lock['records'][name]['input']
 with np.load(f)as orig:assert all(np.array_equal(z[k],orig[k])for k in orig)
 pp=z['pp'];d=pp[:,1]-pp[:,0]
 z['T']=.5*(z['N']+average(z['N'],d)[d]);np.savez(out,**z)
 a=dict(out=sha(out),input=sha(f));write(rec,a);print(name,'normal',flush=True);return a
def labels(task):
 st,c=task;name=st+'_'+c
 with np.load(D/'normal'/f'{name}.npz')as z:pp=z['pp'];valid=z['valid']
 g,key,r=fetch(st,c,dict(H9='target',PP2='response',HeLa='Yn')[st])
 counts0=counts(pp,key,g)
 parts={};failed=[];depth=float(g['depth'])/1.e6
 for b in blocks(st,c):
  sel=pp[:,0]//100==b;ij=pp[sel]-b*100;ct=counts0[sel];v=valid[100*b:100*b+100];f=D/'labels'/f'{name}_{b}.npz'
  try:z=profiles(100,ij,ct/depth,v)
  except AssertionError:
   z={w:np.full(100,np.nan) for w in [10,20]};failed.append(int(b))
  np.savez(f,ct=ct,depth=depth,ij=ij,y10=z[10],y20=z[20])
  parts[f.name]=sha(f)
 print(name,len(parts),'unavailable',failed,flush=True)
 return dict(files=parts,failed=failed,depth=depth,source=r['sha256'])
if __name__=='__main__':
 configure();D.mkdir(exist_ok=True,parents=True);assert not(D/'DATA.json').exists()
 for key in ('normal','labels'):(D/key).mkdir(exist_ok=True)
 tasks=[(st,c)for st in studies for c in CH]
 design={st+'_'+c:roster(st,c)for st,c in tasks}
 write(D/'roster.json',design)
 with cf.ThreadPoolExecutor(3)as pool:
  x=dict(zip(design,pool.map(cache,tasks)))
  y=dict(zip(design,pool.map(labels,tasks)))
 write(D/'DATA.json',dict(normal=x,labels=y,plan=sha(O/'adapt_design.md'),roster=sha(D/'roster.json'),source=sha(M/'LOCK.json'),script=sha(Path(__file__))))

"""Apply the released evaluation loop on the frozen common-input predictions."""
from extension import *
from metrics import *
from evaluate import curves,balance,local_error
from linear import average
from threadpoolctl import threadpool_limits
def compute(study,c,pp,valid,N,target,maps,templ,failed):
    n=len(valid);blocks=np.setdiff1d(np.unique(pp[:,0]//100),failed);d=np.diff(pp,axis=1).ravel()
    for m in sorted({a for a,s in maps}):
        maps[m,'mean3']=np.mean([maps[m,f's{sd}'] for sd in SEEDS],axis=0)
    if True:
        maps['Normal','fixed']=N
        maps['Template','fixed']=templ
    assert len(maps)>0
    Y=curves(study,pp,valid,blocks,target)
    T=balance(study,pp,valid,blocks,target)
    nc=curves(study,pp,valid,blocks,N)
    ss=ssim_prepare(n,pp,np.log1p(target));l,r=edges(pp,n)
    byd={k:np.flatnonzero(d==k) for k in range(2,39)}
    raw={};scores=[];dist=[];calls_list=[];events=[];losses=[];details=[]
    stack={'pp':pp.astype('i'),'N':N,'Y':target}
    for w in [10,20]:
        raw[w]=valid&np.isfinite(Y[w])&np.isfinite(nc[w])
        assert raw[w].sum()>0
        stack[f'valid_{w}']=raw[w]
        stack[f'Y_{w}']=Y[w];stack[f'N_{w}']=nc[w]
    for (method,seed),v in maps.items():
        meta=dict(study=study,chrom=c,model=method,seed=seed)
        p=curves(study,pp,valid,blocks,v)
        pb=balance(study,pp,valid,blocks,v)
        losses.extend([{**meta,**r} for r in local_error(pp,blocks,v,target,pb,T)])
        stat=stats(target,v,N,pp,ss,byd,l,r,meta,dist)
        if seed in ('mean3','fixed'):stack[method]=v
        for w,ok in raw.items():
            check=25*w
            assert np.isfinite(p[w][ok]).all()
            if seed in ('mean3','fixed'):stack[f'{method}_{w}']=p[w]
            a=dict(**meta,kb=check)
            b=calls(p[w],ok);truth=calls(Y[w],ok);normal=calls(nc[w],ok)
            fixed=set(budget_candidates(p[w],ok,len(normal)))
            m=structural(p[w],Y[w],nc[w],ok)
            assert np.isclose(m['fixed_budget_boundary_recall'],len(fixed&truth)/len(truth))
            scores.append(dict(**a,n_pairs=len(pp),blocks=len(blocks),**m,**stat,budget_tp=len(fixed&truth),
                         budget_precision=len(fixed&truth)/len(fixed),budget_f1=2*len(fixed&truth)/(len(fixed)+len(truth))))
            for pos in sorted(truth|b|fixed|normal):
                events.append(dict(**a,bin25=pos,truth=int(pos in truth),default=int(pos in b),fixed=int(pos in fixed),normal=int(pos in normal)))
            for t in blocks:
                region=set(range(t*100,t*100+100));g=truth&region
                calls_list.append(dict(**a,block=t,centers=ok[t*100:t*100+100].sum(),truth=len(g),tp=len(g&b),
                                       calls=len(region&b),budget_tp=len(g&fixed),budget_calls=len(region&fixed)))
    return (scores,dist,calls_list,events,losses),stack

def process(st,c):
 configure();lock=J(D/'LOCK.json')
 assert lock['code']==sha(O/'extension.py')and lock['plan']==sha(O/'PLAN.md')
 assert all(sha(D/f)==v for f,v in lock['predictions'].items()if f.endswith('.npz'))
 name=st+'_'+c;out=D/'scored'/name;out.mkdir(exist_ok=True,parents=True)
 record=lock['records'][name]
 f=D/(name+'_input.npz');assert sha(f)==record['input']
 with np.load(f)as inp:pp=inp['pp'];N=inp['N'];valid=inp['valid']
 maps={}
 with np.load(D/(name+'.npz'))as pred:
  assert np.array_equal(pp,pred['pp'])
  for a in lock['models']:
   for sd in SEEDS:maps[a,f's{sd}']=pred[f'{a}_s{sd}']
 g,key,r=fetch(st,c,dict(H9='target',PP2='response',HeLa='Yn')[st])
 assert int(g['length'])==record['length']and len(g['valid'])==len(valid)
 ct=counts(pp,key,g);y=ct*1e6/float(g['depth'])
 if st=='H9':
  with np.load(ROOT/'evaluation'/f'H9_{c}.npz')as z:
   assert np.array_equal(z['pp'],pp)and np.allclose(z['Y'],y,atol=1e-8)
 n=len(valid);blocks=np.unique(pp[:,0]//100)
 ref,failed=blockprofiles(pp,valid,blocks,y)
 nc,err=blockprofiles(pp,valid,blocks,N);assert not err
 delta=[int((valid&np.isfinite(nc[w])&~np.isfinite(ref[w])).sum())for w in (10,20)]
 maskbad=int((~g['valid'][pp].all(axis=1)).sum())
 d=pp[:,1]-pp[:,0];templ=.5*(N+average(N,d)[d])
 keep=g['valid'][pp].all(1)
 valid=valid&g['valid'];pp,N,y,templ=[v[keep]for v in (pp,N,y,templ)]
 maps={k:v[keep]for k,v in maps.items()}
 assert np.array_equal(np.unique(pp[:,0]//100),blocks)
 ref,failed=blockprofiles(pp,valid,blocks,y)
 nc,err=blockprofiles(pp,valid,blocks,N);assert not err
 eligible=[int((valid&np.isfinite(nc[w])&np.isfinite(ref[w])).sum())for w in (10,20)]
 status=dict(eligible=eligible,retained=len(pp),study=st,chrom=c,treated_hash=r['sha256'],depth=int(g['depth']),failed=failed,missing_centers=delta,treated_mask_diff=maskbad,code=sha(Path(__file__)),lock=sha(D/'LOCK.json'))
 write(out/'status.json',status)
 print('reference',name,failed,delta,maskbad,flush=True)
 assert len(failed)<len(blocks)
 a,stack=compute(st,c,pp,valid,N,y,maps,templ,failed)
 files={}
 for data,k in zip(a,['scores','distances','blocks','events','errors']):
  suffix='.csv.gz' if k in ('events','distances','errors')else '.csv'
  f=out/(k+suffix)
  pd.DataFrame(data).to_csv(f,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0}if k in ('events','distances','errors')else None)
  files[f.name]=sha(f)
 if c=='chr3':
  b=int(blocks[0]);i=b*100+10;sel=(pp[:,0]>=i)&(pp[:,1]<i+80)
  np.savez(out/'plot.npz',lo=i,**{k:stack[k][sel] for k in ['N','pp','Y']+arms+['Template','Linear']})
  files['plot.npz']=sha(out/'plot.npz')
 write(out/'done.json',dict(**status,files=files))
 print('scored',name,len(a[0]),flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for st in sys.argv[1:]or sources:
   for c in CH:
    out=D/'scored'/(st+'_'+c)
    if (out/'done.json').exists():
     a=J(out/'done.json');assert a['lock']==sha(D/'LOCK.json')and a['code']==sha(Path(__file__))
     assert all(sha(out/n)==v for n,v in a['files'].items());continue
    process(st,c)
    gc.collect()

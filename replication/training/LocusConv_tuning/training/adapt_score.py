"""Apply the released evaluation loop on the frozen common-input predictions."""
from adapt_data import *
import subprocess
from metrics import *
from evaluate import curves,balance,local_error
from linear import average
from threadpoolctl import threadpool_limits
def compute(study,c,pp,valid,N,target,maps,templ,failed):
    n=len(valid);blocks=np.setdiff1d(np.unique(pp[:,0]//100),failed);d=np.diff(pp,axis=1).ravel()
    for m in sorted({a for a,s in maps if s!='fixed'}):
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
 configure();name=st+'_'+c
 pin=J(D/'PREDICTIONS.json');assert len(pin['files'])==48
 out=D/'scored'/name;out.mkdir(exist_ok=True,parents=True)
 if (out/'done.json').exists():
  a=J(out/'done.json');assert a['code']==sha(Path(__file__)) and a['lock']==sha(D/'PREDICTIONS.json')
  assert all(sha(out/k)==v for k,v in a['files'].items());return
 record=lock['records'][name]
 f=M/(name+'_input.npz');assert sha(f)==record['input']
 with np.load(f)as inp:pp=inp['pp'];N=inp['N'];valid=inp['valid']
 maps={}
 for l in budgets:
  sub=D/'fits'/name/l;f=sub/'done.json'
  assert pin['files'][f.relative_to(D).as_posix()]==sha(f) and J(f)['pred']==sha(sub/'pred.npz')and J(f)['end']<pin['time']
  with np.load(sub/'pred.npz')as pred:
   for a in ['BlockShape','Off']:
    for sd in SEEDS:maps[a+'_'+l,f's{sd}']=pred[f'{a}_s{sd}']
   maps['Fit_'+l,'fixed']=pred['distance']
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
 status=dict(eligible=eligible,retained=len(pp),study=st,chrom=c,treated_hash=r['sha256'],depth=int(g['depth']),failed=failed,missing_centers=delta,treated_mask_diff=maskbad,code=sha(Path(__file__)),lock=sha(D/'PREDICTIONS.json'))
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

 old=M/'scored'/name;orig=J(old/'done.json')
 assert all(orig[k]==status[k] for k in ('treated_hash','depth','retained','eligible','failed'))
 assert len(a[0])==76 and len(a[1])==38*37
 v=pd.read_csv(out/'scores.csv');u=pd.read_csv(old/'scores.csv')
 keys=['model','kb'];cols=['calls','tp','truth','f1','shape','distance_pcc','response_rmse']
 def controls(q):return q.query("model in ('Normal','Template')").set_index(keys).sort_index()[cols]
 pd.testing.assert_frame_equal(controls(v),controls(u),atol=1.e-10,rtol=1.e-9)
 if c=='chr3':
  b=int(blocks[0]);i=b*100+10;sel=(pp[:,0]>=i)&(pp[:,1]<i+80)
  np.savez(out/'plot.npz',lo=i,**{k:v[sel] for k,v in stack.items() if len(v)==len(sel)})
  files['plot.npz']=sha(out/'plot.npz')
 write(out/'done.json',dict(**status,files=files))
 print('verified',name,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:
  with threadpool_limits(limits=1):process(*sys.argv[1:])
 else:
  while not (D/'PREDICTIONS.json').exists():time.sleep(3)
  with cf.ThreadPoolExecutor(5)as pool:
   fs=[pool.submit(subprocess.run,[sys.executable,'-B',str(Path(__file__).resolve()),st,c],check=True)for st in studies for c in CH]
   for f in cf.as_completed(fs):f.result()

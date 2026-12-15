from rebuild import *
import time,hashlib
from train_cnn import ARMS,SEEDS,FOLDS,configure
from study import ROOT,fold,read_arrays
from infer import read_models,apply
from evaluate import curves,structural,ssim_prepare,stats,edges
import pandas as pd
OUT=O/'thin'
def run():
 configure();OUT.mkdir(exist_ok=True)
 ctx={k:fold(k)[1]for k in FOLDS}
 nets={};hashes=J(ROOT/'SHA256.json')
 for arm,rel in zip(ARMS,['weights','poisson_weights','nested_weights']):
  mods,h=read_models(None,ROOT/rel,[arm],'cuda')
  assert all(hashes[rel+'/'+s]==v for s,v in h.items())
  nets.update(mods)
 verify={r['chrom']:r for r in J(O/'rebuild.json')}
 archived=pd.concat([pd.read_csv(ROOT/f/'metrics.csv') for f in ('all_results','nested_results')])
 for c in sys.argv[1:]:
  old=normal('RPE',c);raw,src=read(c)
  assert verify[c]['source']==src and max(verify[c]['maxdelta'].values())<1e-5
  pp=old['pp'];v=old['valid'];N=old['N'];n=len(v)
  name=f'RPE_{c}.npz';path=ROOT/'evaluation'/name
  assert sha(path)==J(path.parent/'RECORD.json')['files'][name]
  ref=read_arrays(path);assert np.array_equal(pp,ref['pp'])
  target=ref['Y'];blocks=np.unique(pp[:,0]//100)
  Y=curves('RPE',pp,v,blocks,target);nc=curves('RPE',pp,v,blocks,N)
  good={k:v&np.isfinite(Y[k])&np.isfinite(nc[k]) for k in [10,20]}
  ss=ssim_prepare(n,pp,np.log1p(target));l,r=edges(pp,n);d=pp[:,1]-pp[:,0]
  by={k:np.flatnonzero(d==k) for k in range(2,39)}
  for rep in range(21):
   out=OUT/f'{c}_{rep:02d}.csv';meta=out.with_suffix('.json')
   if meta.exists():
    rec=J(meta);assert sha(out)==rec['sha256'];continue
   start=time.monotonic()
   z,diag=make_input(c,old,raw,rep or None)
   if not rep:assert all(np.allclose(z[f],old[f],atol=1e-6,rtol=0)for f in z)
   rates=apply(z,nets,ctx,'cuda');del z
   dt=time.monotonic()-start;rows=[];ds=[]
   diag.update(draw=rep,predictions={m:hashlib.sha256(a.tobytes()).hexdigest() for m,a in rates.items()})
   for arm in ARMS:
    for seed in SEEDS:
     m=dict(study='RPE',chrom=c,model=arm,seed=f's{seed}',draw=rep)
     u=rates[f'{arm}_s{seed}'];pred=curves('RPE',pp,v,blocks,u)
     stat=stats(target,u,N,pp,ss,by,l,r,m,ds)
     for w,ok in good.items():
      assert np.isfinite(pred[w][ok]).all()
      row=dict(**m,kb=25*w,**structural(pred[w],Y[w],nc[w],ok),**stat)
      if not rep:
       ar=archived[(archived.study=='RPE')&(archived.chrom==c)&(archived.model==arm)&(archived.seed==m['seed'])&(archived.kb==row['kb'])]
       assert len(ar)==1 and abs(row['f1']-ar.iloc[0].f1)<1e-7,(row,ar.f1)
      rows.append(row)
   pd.DataFrame(rows).to_csv(out,index=False,float_format='%.12g')
   pd.DataFrame(ds).to_csv(out.with_suffix('.dist'),index=False,float_format='%.12g')
   diag.update(sha256=sha(out),code=sha(Path(__file__)),build=sha(O/'rebuild.py'))
   write(meta,diag)
   print(c,rep,round(dt,2),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':run()

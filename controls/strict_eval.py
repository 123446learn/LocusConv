"""Freeze all predictions before loading held-out responses."""
from strict import *
from infer import apply,read_models
from evaluate import compute
import pandas as pd
dest=Path(os.environ['CHECK_PREDICTIONS'])
def predict():
 configure();dest.mkdir(parents=True,exist_ok=True)
 assert not (dest/'LOCK.json').exists()
 hashes={};ctx={};fit=J(OUT/'fold1/fit.json')['normal']
 for k in FOLDS:
  s=OUT/f'fold{k}';par=J(s/'fit.json')
  assert fit==par['normal']
  ctx[k]=study.read_arrays(s/'context.npz')
  assert digest(ctx[k])==par['context']
  for arm in ARMS:
   for seed in SEEDS:
    key=f'fold{k}/{arm}_s{seed}.pt'
    r=J((OUT/key).with_suffix('.json'))
    assert r['initial']==statehash(model(seed))and r['code']==sha(O/'strict.py')
    hashes[key]=r['weights']
 nets,checks=read_models(hashes,OUT,ARMS,'cuda');assert checks==hashes
 for (name,sd,k),net in nets.items():assert statehash(net)==J(OUT/f'fold{k}/{name}_s{sd}.json')['final']
 pred={};inputs={}
 for c in COHORTS['RPE']:
  z=build(c,fit);inputs[c]=digest(z)
  rates=apply(z,nets,ctx,'cuda')
  assert len(rates)==len(ARMS)*3
  f=dest/f'RPE_{c}.npz'
  np.savez(f,pp=z['pp'].astype('i'),**rates)
  pred[f.name]=sha(f)
  print('frozen',c,len(z['pp']),flush=True)
  del z,rates
 write(dest/'LOCK.json',dict(models=ARMS,studies=['RPE'],predictions=pred,inputs=inputs,weights=hashes))
def score():
 configure();lock=J(dest/'LOCK.json');assert lock['models']==ARMS
 out=[[]for i in range(5)]
 for c in COHORTS['RPE']:
  parts,stack=compute('RPE',c,lock,dest,None,False)
  for x,v in zip(out,parts):x.extend(v)
  if c=='chr1':
   sel=(stack['pp'][:,0]>=110)&(stack['pp'][:,1]<190)
   assert sel.sum()==2183
   np.savez(OUT/'panel.npz',**{a:stack[a][sel]for a in ['pp','Y','N']+ARMS})
  print('scored',c,len(parts[0]),flush=True)
  del stack
 for rows,n in zip(out,['scores','distances','blocks','events','errors']):
  suffix='.csv'if n in ['scores','blocks']else '.csv.gz'
  pd.DataFrame(rows).to_csv(OUT/(n+suffix),index=False,lineterminator='\n',compression=None if suffix=='.csv' else {'method':'gzip','mtime':0})
 print(pd.DataFrame(out[0]).query("seed!='mean3'").groupby(['kb','model']).f1.mean())
if __name__=='__main__':
 if not (dest/'LOCK.json').exists():predict()
 score()

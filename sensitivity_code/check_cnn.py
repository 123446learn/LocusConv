from train_cnn import *
import study,pandas as pd
from infer import apply
from evaluate import compute
P=OUT/'predictions'
def check():
 configure();nets={};refs={};dev='cuda'
 ctx={k:study.fold(k)[1]for k in FOLDS}
 for k in FOLDS:
  for sd in SEEDS:
   init=statehash(make(sd))
   for arm in ARMS:
    f=OUT/f'fold{k}/{arm}_s{sd}.pt'
    t=J(f.with_suffix('.json'))
    assert t['initial']==init and t['final_file']==sha(f) and t['step']==360 and t['code']==sha(OUT.parent/'train_cnn.py')
    m=make(sd);m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));assert statehash(m)==t['final']
    refs[f.relative_to(OUT).as_posix()]=t['final_file']
    nets[arm,sd,k]=m.eval().to(dev)
 P.mkdir(parents=True,exist_ok=True)
 if not (P/'LOCK.json').exists():
  hashes={}
  for st,cs in study.COHORTS.items():
   for c in cs:
    z=study.normal(st,c);f=P/f'{st}_{c}.npz'
    np.savez(f,pp=z['pp'].astype('i'),**apply(z,nets,ctx,dev))
    hashes[f.name]=sha(f);del z
    print('freeze',f.name,flush=True)
  write(P/'LOCK.json',dict(models=ARMS,predictions=hashes,weights=refs))
 lock=J(P/'LOCK.json');assert lock['weights']==refs
 rows=[[]for i in range(5)]
 for st,cs in study.COHORTS.items():
  for c in cs:
   parts,stack=compute(st,c,lock,P,None,False)
   for r,q in zip(rows,parts):r.extend(q)
   if (st,c)in [('RPE','chr1'),('H9','chr3')]:
    sel=(stack['pp'][:,0]>=dict(RPE=110,H9=10)[st])&(stack['pp'][:,1]<dict(RPE=190,H9=90)[st])
    np.savez(OUT/f'{st}_panel.npz',**{n:stack[n][sel] for n in ['pp','N','Y',*ARMS]})
   print('score',st,c,flush=True)
 for key,r in zip(['scores','distances','blocks','events','errors'],rows):
  pd.DataFrame(r).to_csv(OUT/(key+'.csv'),index=False,float_format='%.12g')
 print(pd.DataFrame(rows[0]).query("seed=='mean3'").groupby(['study','kb','model']).mean(numeric_only=True).iloc[:,:8])
if __name__=='__main__':check()

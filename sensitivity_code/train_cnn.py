"""Matched two-scale ablation. Inputs use the archived study.py format."""
import os,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,os.environ['LOCUS_LEGACY'])
import torch,numpy as np
from torch import nn
from study import DEV,SEEDS,FOLDS,configure,fold,allow_one_fold,fit_set,verified,write,J,sha,statehash
from model import Source,struct_terms,profiles,LOSSES
from poisson_fit import attach,kl,profile
from comparators import ConvEncoder
OUT=Path(__file__).resolve().parent/'cnn'
ARMS=['Off','Profiled','BlockShape']
class CNN(ConvEncoder):
 def forward(self,node):
  return super().forward(node,None,None,None)
def make(seed):
 m=Source();m.encoder=CNN(32)
 for name,mod in m.named_modules():
  if isinstance(mod,(nn.Linear,nn.Conv1d,nn.LayerNorm)):
   torch.manual_seed((seed+int(hashlib.sha256(name.encode()).hexdigest()[:8],16))%2147483647);mod.reset_parameters()
 for head in [m.decoder,m.profile_head]:
  nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
 assert sum(p.numel()for p in m.parameters())==75330
 return m
def loss(m,node,t,arm,cal):
 eta=m(m.encoder(node),t.ij,t.x,t.base,t.ok)
 rate=eta.exp()
 u,v=struct_terms(profiles(rate,t.geo),t.target)
 a,b,c=cal['structure_used']
 structural=a*(.5*u/b+.5*v/c)
 if arm=='Off':return structural,0.
 mu=t.ex*rate.double()
 with torch.no_grad():
  scale=profile(mu,t)if arm=='Profiled'else t.r.sum()/mu.sum()
  chk=(abs((t.A.T@(mu*scale))/t.totals-1).max() if arm=='Profiled'else abs((mu*scale).sum()/t.r.sum()-1)).item()
  assert chk<1.e-8
 return structural+cal['pixel_scale'][LOSSES[1]]*kl(t.r,mu*scale),chk
def fit(k):
 configure();folder=OUT/('fold'+str(k));folder.mkdir(exist_ok=True,parents=True)
 access=allow_one_fold(k,folder);cfg,ctx=fold(k)
 train=[fit_set(k,c,'cuda',cfg,ctx)for c in DEV]
 for n,ts in train:
  for t in ts:attach(t,'cuda')
 for sd in SEEDS:
  ref=next(r for r in cfg['reference']if r['seed']==sd)
  src=verified(f'data/fold{k}/order_{sd}.npy');assert sha(src)==ref['schedule_sha256']
  order=np.load(src);assert order.shape==(360,2)
  init=statehash(make(sd))
  for arm in ARMS:
   w=folder/f'{arm}_s{sd}.pt';p=w.with_suffix('.json')
   if p.exists():
    rec=J(p);assert rec['final_file']==sha(w)and rec['code']==sha(Path(__file__))and rec['initial']==init;continue
   m=make(sd).cuda();assert statehash(m)==init
   opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01)
   t0=time.perf_counter();trace=[];maxerr=0.
   for i in range(360):
    opt.zero_grad(set_to_none=True)
    vals=[loss(m,x,ts[order[i,j]],arm,cfg)for j,(x,ts)in enumerate(train)]
    maxerr=max(maxerr,*(u[1]for u in vals))
    ls=torch.stack([a[0]for a in vals]).mean()
    ls.backward();grad=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    assert torch.isfinite(ls)
    if i%30==0 or i==359:trace.append([i+1,ls.item(),grad.item()])
    opt.step()
   assert all(v.grad is not None for v in m.parameters())
   torch.save(m.state_dict(),w)
   test=make(sd);test.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));assert statehash(test)==statehash(m)
   seconds=time.perf_counter()-t0
   write(p,dict(arm=arm,seed=sd,fold=k,step=360,trace=trace,code=sha(Path(__file__)),initial=init,final=statehash(m),order=sha(src),final_file=sha(w),access=sorted(access),maxerr=maxerr,seconds=seconds))
   print(k,sd,arm,'ok',round(seconds,1),flush=True)
if __name__=='__main__':fit(int(sys.argv[1]))

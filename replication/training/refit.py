"""Exploratory, matched-input RPE fits. External data never enter this process."""
from extension import *
import study
from study import DEV,verified,statehash
from model import model,LOSSES,profiles,struct_terms,unit_loss
from poisson_fit import attach,profile,kl
from nested_fit import components
ix=np.r_[0:72,80:152,160:232,254:266]
def absent():
 p=J(CONFIG)['core_scaler'];v=np.zeros(266,np.float32)
 v-=np.asarray(p['mean'])[:266];v/=np.asarray(p['scale'])[:266]
 return v[ix]
def train(k,arms,device='cuda'):
 configure();out=D/'matched'/f'fold{k}';out.mkdir(parents=True,exist_ok=True)
 access=study.allow_one_fold(k,out);cfg,ctx=fold(k)
 src=study.normal
 def blank(st,c):
  a=src(st,c);a['node'][:,:72]=0;a['x'][:,ix]=absent()
  return a
 study.normal=blank
 ts=[study.fit_set(k,c,device,cfg,ctx)for c in DEV]
 for node,blocks in ts:
  for t in blocks:attach(t,device)
 print('ready',k,flush=True)
 for sd in SEEDS:
  src=verified(f'data/fold{k}/order_{sd}.npy');order=np.load(src)
  ref=next(r for r in cfg['reference']if r['seed']==sd)
  assert sha(src)==ref['schedule_sha256']and order.shape==(360,2)
  for name in arms:
   assert name in arms
   f=out/f'{name}_s{sd}.pt';rec=f.with_suffix('.json')
   if rec.exists():
    r=J(rec);assert r['weights']==sha(f)and r['code']==sha(Path(__file__));continue
   t0=time.time();net=model(sd).to(device);init=statehash(net);trace=[];err=0.
   opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
   for i in range(360):
    opt.zero_grad(set_to_none=True);losses=[]
    for j,(node,blocks)in enumerate(ts):
     t=blocks[order[i,j]]
     q=net(net.encoder(node),t.ij,t.x,t.base,t.ok).exp()
     u,v=struct_terms(profiles(q,t.geo),t.target);a,b,c=cfg['structure_used'];loss=a*(.5*u/b+.5*v/c)
     if name=='Full':
      pixel=(unit_loss(q,t.y,t.counts,t.exposure,t.alpha,LOSSES[2])*t.wt).sum()
      loss=loss+cfg['pixel_scale'][LOSSES[2]]*pixel
     elif name!='Off':
      m=t.ex*q.double()
      if name=='Poisson':v=kl(t.r,m)
      elif name in ('BlockShape','BlockTotal'):
       pattern=kl(t.r,m*(t.r.sum()/m.sum()).detach())
       v=pattern if name=='BlockShape' else kl(t.r,m)-pattern
      else:
       p,b,a,pattern,total,_,_,e=components(m,t)
       err=torch.maximum(torch.as_tensor(err,device=device),e)
       v={'Profiled':p,'BinShare':b,'PairTotal':p+a,'Margins':a+b}[name]
      loss=loss+cfg['pixel_scale'][LOSSES[1]]*v
     losses.append(loss)
    ls=torch.stack(losses).mean();ls.backward()
    g=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    if i%60==0 or i==359:trace.append([i+1,float(ls.detach()),float(g)])
    opt.step()
   assert err<1.e-8 and torch.isfinite(ls)
   torch.save(net.state_dict(),f)
   write(rec,dict(fold=k,seed=sd,model=name,trace=trace,initial=init,final=statehash(net),schedule=sha(src),maxerr=float(err),plan=sha(O/"refit_plan.md"),access=sorted(access),weights=sha(f),code=sha(Path(__file__))))
   print(k,sd,name,round(time.time()-t0,2),flush=True)
if __name__=='__main__':train(int(sys.argv[1]),arms)

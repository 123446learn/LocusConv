"""Training-chromosome preprocessing and contact assignment controls."""
from pathlib import Path
import sys,os
O=Path(__file__).resolve().parent
A=Path(os.environ.get('C5_ROOT',O.parents[3]))
sys.path[:0]=[os.environ['LOCUS_LEGACY'],os.environ.get('FEATURE_CODE',str(A/'release/nipbl_matrix_v1'))]
import numpy as np,torch,time,hashlib
from features import FoldData
from profiles import features
import study
from study import J,write,DEV,SEEDS,COHORTS,FOLDS,configure,verified,sha,statehash
from model import model,LOSSES,profiles,struct_terms,unit_loss
from poisson_fit import attach,profile,kl
TRACKS=J(O/'track_ids.json')
MARKS=['CTCF','RAD21','H3K27ac','H3K4me3','H3K36me3','H3K27me3']
ARMS=['Structure','Pairs','Permuted','Equal','NB','NBhalf','NBdouble']
OUT=Path(os.environ.get('CHECK_DIR',O/'strict'))
original=study.normal
def value(c,k):
 assert c in DEV+COHORTS['RPE'] and k in ('valid','normal','row')
 return np.load(A/f'data/derived/near_far_benchmark_v1/{c}/{k}.npy',mmap_mode='r')
def raw(c):
 assert c in DEV+COHORTS['RPE']
 with np.load(A/f'reference/near_far_benchmark_v1/raw/protein/{c}.npz') as t:
  x=t['mean'];cov=t['coverage'];ids=t['accessions'].astype(str).tolist()
 return {i:(a,b)for i,a,b in zip(ids,x,cov)}
def track(rec,t,floor):
 x,u=rec[t['accession']];y,v=rec[t['input']]
 ok=(y>0)&(np.minimum(u,v)>0)
 return np.log1p(x/np.maximum(y,floor)),np.minimum(u,v)*ok,ok
def fitnormal():
 r=[raw(c)for c in DEV];par=[]
 for t in TRACKS:
  arrays=[g[t['input']][0]for g in r];floor=float(np.percentile(np.concatenate([x[x>0] for x in arrays]),1))
  ok=[]
  for g in r:
   z,_,m=track(g,t,floor);ok.append(z[m])
  z=np.concatenate(ok);par.append((floor,float(z.mean()),max(float(z.std()),1.e-6)))
 means=[]
 for c in DEV:
  m=value(c,'normal');v=value(c,'valid')
  means.append([np.diagonal(m,offset=d)[v[:len(v)-d]&v[d:]].mean(dtype='d')for d in range(39)])
 return dict(source=list(DEV),tracks=par,e0=(np.mean(means,axis=0)+1e-8).tolist())
def build(c,fit):
 assert fit['source']==list(DEV)
 raw0=raw(c);vv=[];ss=[]
 for t,(fl,mu,sd) in zip(TRACKS,fit['tracks']):
  x,z,good=track(raw0,t,fl);vv.append(np.where(good,(x-mu)/sd,0)*z);ss.append(z)
 vv=np.stack(vv);ss=np.stack(ss)
 n=len(value(c,'valid'));sub=np.zeros((6,n*5),'f');support=np.zeros_like(sub)
 for m,k in enumerate(MARKS):
  j=[i for i,t in enumerate(TRACKS)if t['marker']==k];den=ss[j].sum(0)
  sub[m,:len(den)]=vv[j].sum(0)/np.maximum(den,1e-8);support[m,:len(den)]=den/len(j)
 sub=sub.reshape(6,n,5).transpose(1,0,2);support=support.reshape(6,n,5).transpose(1,0,2)
 protein=(sub*support).sum(2)/np.maximum(support.sum(2),1e-8)
 node=np.concatenate([sub.reshape(n,30),support.reshape(n,30),protein,support.mean(2),value(c,'row')],1).astype('f')
 # Reuse the normal-only geometric mask and pair indices. No cached x or node enters the model.
 with np.load(verified(f'data/inputs/RPE_{c}.npz'))as g:
  pp=g['pp'].astype('int64');valid=g['valid'];N=g['N'];av0=g['av']
 data=FoldData();data.arrays={'x':{'normal':value(c,'normal')}};data.e0=np.array(fit['e0'],dtype='f')
 data.node={'x':node};data.protein={'x':protein}
 assert np.array_equal(N,data.arrays['x']['normal'][pp[:,0],pp[:,1]])
 with np.load(A/f'data/derived/near_far_profile_v1/{c}.npz')as g:
  pr={k:g[k]for k in ['valid','embedding','pearson','residual_cosine','shared_fraction','row_sd','row_mean']}
 av=pr['valid'][pp[:,0]//4]&pr['valid'][pp[:,1]//4];assert np.array_equal(av,av0)
 x=np.empty((len(pp),286),'f')
 for off in range(0,len(pp),24576):
  sl=slice(off,off+24576);p=pp[sl];x[sl,:266]=data.features('x',p);x[sl,266:]=features(pr,p)
 assert np.isfinite(x).all()and np.isfinite(node).all()
 return dict(pp=pp,node=node,x=x,valid=valid,av=av,N=N)
def digest(z):return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()for k,v in z.items()}
def setup(k,z):
 cfg,ctx=study.fold(k);xs=[];ws=[];avail=[]
 for c in DEV:
  valid=np.isin(z[c]['pp'][:,0]//100,cfg['fit_blocks'][c]);x=z[c]['x'][valid]
  d=np.diff(z[c]['pp'][valid],axis=1).ravel()
  assert np.array_equal(z[c]['pp'][valid],np.load(verified(f'data/fold{k}/{c}_fit.npz'))['pairs'])
  w=ctx['weight_'+c];assert len(w)==len(x) and np.isclose(w.sum(),.5)
  xs.append(x.astype('d'));ws.append(w);avail.append(z[c]['av'][valid])
 x=np.vstack(xs);w=np.concatenate(ws);av=np.concatenate(avail)
 mu=w@x;sd=np.maximum(1.e-4,np.sqrt(w@np.square(x-mu)))
 ww=w[av]/w[av].sum();mu[266:]=ww@x[av,266:];sd[266:]=np.maximum(1.e-4,np.sqrt(ww@np.square(x[av,266:]-mu[266:])))
 return cfg,dict(mean=mu,sd=sd,log_cpm=ctx['log_cpm'])
def arrhash(f):return sha(f)
def train(k,arms,device='cuda'):
 configure();out=OUT/f'fold{k}';out.mkdir(parents=True,exist_ok=True)
 access=study.allow_one_fold(k,out)
 fit=fitnormal();z={c:build(c,fit)for c in DEV};cfg,ctx=setup(k,z)
 study.normal=lambda st,c:z[c]
 ts=[study.fit_set(k,c,device,cfg,ctx)for c in DEV]
 fixed=total=0
 for node,blocks in ts:
  for t in blocks:
   attach(t,device)
   d=np.diff(t.ij.cpu().numpy(),axis=1).ravel()
   perm=np.arange(len(d));rng=np.random.default_rng(260215+1000*int(t.c[3:])+int(t.block))
   for j in np.unique(d):
    loc=np.flatnonzero(d==j);perm[loc]=rng.permutation(loc)
   assert np.array_equal(d[perm],d)
   fixed+=int((perm==np.arange(len(d))).sum());total+=len(d)
   t.perm=torch.as_tensor(perm,device=device)
   t.equal=t.ex*(t.counts.double()/t.exposure.double()[None,:]).mean(1)
   t.eqtot=t.A.T@t.equal;assert t.eqtot.min()>0
 np.savez(out/'context.npz',**ctx)
 write(out/'fit.json',dict(normal=fit,inputs={c:digest(a)for c,a in z.items()},fixed=fixed,total=total,context=digest(ctx)))
 print('fit normal data',k,total,fixed,flush=True)
 for sd in SEEDS:
  src=verified(f'data/fold{k}/order_{sd}.npy');order=np.load(src)
  ref=next(r for r in cfg['reference']if r['seed']==sd)
  assert sha(src)==ref['schedule_sha256']and order.shape==(360,2)
  for name in arms:
   assert name in ARMS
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
     if name.startswith('NB'):
      disp={'NB':1.,'NBhalf':.5,'NBdouble':2.}[name]
      pixel=(unit_loss(q,t.y,t.counts,t.exposure,t.alpha*disp,LOSSES[2])*t.wt).sum()
      loss=loss+cfg['pixel_scale'][LOSSES[2]]*pixel
     elif name!='Structure':
      mu=t.ex*(q[t.perm]if name=='Permuted'else q).double()
      target=t.equal if name=='Equal'else t.r
      t.totals=t.eqtot if name=='Equal'else t.A.T@t.r
      scale=profile(mu,t)
      with torch.no_grad():err=max(err,float(abs((t.A.T@(mu*scale))/t.totals-1).max()))
      loss=loss+cfg['pixel_scale'][LOSSES[1]]*kl(target,mu*scale)
     losses.append(loss)
    ls=torch.stack(losses).mean();ls.backward()
    g=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    if i%60==0 or i==359:trace.append([i+1,float(ls.detach()),float(g)])
    opt.step()
   assert err<1.e-8 and torch.isfinite(ls)
   torch.save(net.state_dict(),f)
   write(rec,dict(fold=k,seed=sd,model=name,trace=trace,initial=init,final=statehash(net),schedule=sha(src),maxerr=err,access=sorted(access),weights=sha(f),code=sha(Path(__file__))))
   print(k,sd,name,round(time.time()-t0,2),flush=True)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2:]or ARMS)

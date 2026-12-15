"""Fine-tune the exact RPE contact-only LocusConv checkpoints. No test-label access."""
from adapt_data import *
from study import normalized,read_arrays
from model import model,LOSSES,geometry,profiles as predict_profiles,struct_terms
from torch.func import functional_call,stack_module_state
from types import SimpleNamespace as Obj
from itertools import product
import subprocess
ARMS=['BlockShape','Off'];SPEC=list(product(ARMS,SEEDS,FOLDS));m=len(SPEC)
T=lambda a:torch.as_tensor(a,device='cuda')
def matrix(x,I,B):
    z=x.new_zeros((B*10000,));z.scatter_(0,I,x);z=z.view(B,100,100)
    return z+z.transpose(1,2)
class Balance(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,I,B):
        a=matrix(x.double(),I,B);row=a.sum(2);active=row>0
        b=active.double()/torch.sqrt(row.clamp_min(1e-9))
        for _ in range(54):
            r=torch.bmm(a,b.unsqueeze(2)).squeeze(2)*b;b=b/torch.sqrt(r.clamp_min(.01))
        y=a*b.unsqueeze(2)*b.unsqueeze(1)
        for i in range(3):
            r=y.sum(2);H=y+torch.diag_embed(r+1-active.double())
            delta=torch.linalg.solve_ex(H,(r-active.double()).unsqueeze(2))[0].squeeze(2)
            b=b*torch.exp(-delta.clamp(-1,1))
            y=a*b.unsqueeze(2)*b.unsqueeze(1)
        r=y.sum(2);checks.append((r-active.double()).abs().max().detach())
        H=y+torch.diag_embed(r+1-active.double())
        v=y.flatten()[I];ctx.save_for_backward(x,I,v,H);ctx.B=B
        return v
    @staticmethod
    def backward(ctx,g):
        x,I,v,H=ctx.saved_tensors
        u=g*v;rhs=matrix(u,I,ctx.B).sum(2)
        adj=torch.linalg.solve_ex(H,rhs.unsqueeze(2))[0].squeeze(2)
        co=(adj.unsqueeze(2)+adj.unsqueeze(1)).flatten()[I]
        return ((u-v*co)/x.clamp_min(1e-20)).to(x.dtype),None,None
def window(a,w):
    ix=torch.arange(w,100-w,device=a.device)
    z=torch.nn.functional.pad(a.cumsum(2).cumsum(1),(1,0,1,0))
    return z[:,ix+1,ix+w]-z[:,ix+1-w,ix+w]-z[:,ix+1,ix]+z[:,ix+1-w,ix]
def curves(y,I,B,mask):
    a=matrix(Balance.apply(y,I,B),I,B)
    out=[]
    for w,(good,count) in zip([10,20],mask):
        p=torch.log2((window(a,w)/count).clamp_min(1e-9))
        out.append((p-(p*good).sum(1,keepdim=True)/good.sum(1,keepdim=True).clamp_min(1))*good)
    return out

checks=[]
class Net(torch.nn.Module):
 def __init__(self,net):
  super().__init__();self.src=net
 def forward(self,node,ij,x,base,av):
  h=torch.cat([self.src.encoder(t) for t in node])
  return self.src(h,ij,x,base,av).exp()
def forward(params,node,ij,x,base,av):
 def each(p,a,b):
  return functional_call(master,p,(node,ij,a,b,av))
 return torch.vmap(each)(params,x.repeat(m//3,1,1),base.repeat(m//3,1))
def bands(d):return np.searchsorted([6,12,18,38],d)
def inputdata(st,c):
 f=D/'normal'/f'{st}_{c}.npz';assert sha(f)==pins['normal'][st+'_'+c]['out']
 a=Obj(**read_arrays(f));a.d=a.pp[:,1]-a.pp[:,0];a.bs=a.pp[:,0]//100
 return a
def makeblock(st,j,b,a):
 f=D/'labels'/f'{st}_{j}_{b}.npz'
 assert sha(f)==pins['labels'][st+'_'+j]['files'][f.name]
 z=Obj(**read_arrays(f));u=np.where(a.bs==b)[0];assert np.array_equal(a.pp[u]-100*b,z.ij)
 low=min(max(100*b-2,0),len(a.node)-104);assert 0<=low<=100*b
 d=a.d[u];band=bands(d);wt=1./(4*np.bincount(band)[band])
 assert abs(wt.sum()-1)<1e-9
 v=a.valid[b*100:b*100+100];I=z.ij[:,0]*100+z.ij[:,1];mat=np.zeros((1,100,100));mat.ravel()[I]=1
 mat+=mat.transpose(0,2,1).copy()
 masks=[]
 for w,y in [(10,z.y10),(20,z.y20)]:
  ix=np.arange(w,100-w);p=np.pad(mat.cumsum(2).cumsum(1),((0,0),(1,0),(1,0)))
  n=(p[:,ix+1,ix+w]-p[:,ix+1-w,ix+w]-p[:,ix+1,ix]+p[:,ix+1-w,ix]).ravel()
  ok=v[ix]&(n>=.66*(w*w-3))&np.isfinite(y[ix])
  yy=np.zeros(len(ix))
  if ok.any():yy[ok]=y[ix][ok]-y[ix][ok].mean()
  masks.append((ok,np.maximum(n,1),yy))
 t=Obj(node=T(a.node[low:low+104]),ij=T(a.pp[u]-low),x=T(np.stack([normalized(a.x[u],ctx[k])for k in FOLDS])),
  av=T(a.av[u]),base=T(np.stack([ctx[k]['log_cpm'][d].astype('f')for k in FOLDS])),
  masks=masks,I=I,wt=T(wt*float(z.depth)),r=T(wt*z.ct),count=np.bincount(band,z.ct/z.depth),template=np.bincount(band,a.T[u]),
  n=len(d),zero=[int(ok.sum())for ok,n,y in masks],b=b,chrom=j)
 return t
def batch(ts):
 B=len(ts)
 node=[t.node for t in ts];ij=torch.cat([t.ij+104*i for i,t in enumerate(ts)])
 x=torch.cat([t.x for t in ts],dim=1);base=torch.cat([t.base for t in ts],dim=1);av=torch.cat([t.av for t in ts])
 single=np.concatenate([t.I+10000*i for i,t in enumerate(ts)])
 idx=T((single[None]+np.arange(m)[:,None]*10000*B).ravel())
 mask=[];tar=[]
 for h in (0,1):
  ok,n,y=[T(np.stack(a)) for a in zip(*(t.masks[h]for t in ts))]
  mask.append((ok.repeat(m,1),n.repeat(m,1)));tar.append(y)
 return (node,ij,x,base,av),idx,mask,tar
def lossfn(q,ts,idx,mask,tar):
 B=len(ts)
 curve=curves(q.flatten(),idx,B*m,mask);sl=0.
 for (ok,n),a,y in zip(mask,curve,tar):
  e=a.view(m,B,-1)-y;ok=ok[:B];use=ok[:,1:]&ok[:,:-1]
  u=(e**2).sum(2)/ok.sum(1).clamp_min(1)
  v=((e.diff(dim=2)**2)*use).sum(2)/use.sum(1).clamp_min(1)
  sl=sl+.25*(u*alpha[:,None]+v*beta[:,None])
 loss=[]
 for t,p in zip(ts,q.double().split([t.n for t in ts],dim=1)):
  pred=p*t.wt;r=t.r
  mu=pred*(r.sum()/pred.sum(1,keepdim=True)).detach()
  loss.append((torch.xlogy(r,r)-r*mu.log()-r+mu).sum(1))
 return sl.mean(1)+gamma*torch.stack(loss).mean(0)
def schedule(num):
 rng=np.random.default_rng(20261215);z=[]
 while len(z)<288:z+=rng.permutation(num).tolist()
 return np.array(z[:288]).reshape(96,3)
@torch.no_grad()
def replay(p,a,source=False):
 out={}
 for i,(arm,s,k)in enumerate(SPEC):
  n=master.src;n.load_state_dict({key[4:]:v[i] for key,v in p.items()})
  h=n.encoder(T(a.node))
  if i<3:
   pass
  x=a.data[k]
  z=[]
  for j in range(0,len(a.pp),24576):
   u=slice(j,j+24576);z.append(n(h,a.edges[u],x[0][u],x[1][u],a.avail[u]).exp())
  y=torch.cat(z).cpu().numpy()
  assert np.isfinite(y).all() and (y>0).all()
  out.setdefault(f'{arm}_s{s}',[]).append(y)
 return {k:np.mean(v,0,dtype='d')for k,v in out.items()}
def guard(st,c):
 def restrict(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  f=Path(os.fsdecode(args[0]))
  if f.name.startswith(('Yn_','target_','response_')) or '5858334'in f.name or f.name=='target.npy'or f.parent.name in ('evaluation','scored'):raise PermissionError(f)
  if f.parent.name=='labels':
   if f not in allowed:raise PermissionError(f)
   opened.add(f)
 sys.addaudithook(restrict)
def proofcheck(ts,p,q,ls):
 err=[]
 with torch.no_grad():
  for h in [0,9]:
   n=master.src;n.load_state_dict({key[4:]:v[h] for key,v in p.items()})
   vals=[]
   for t,out in zip(ts,q[h].split([t.n for t in ts])):
    a=normal[t.chrom];ids=np.where(a.bs==t.b)[0]
    qp=n(n.encoder(T(a.node)),T(a.pp[ids]),t.x[0],t.base[0],t.av).exp()
    err.append(float((qp-out).abs().max()))
    v=a.valid[t.b*100:t.b*100+100]
    geo=geometry(a.pp[ids]-t.b*100,v,'cuda')
    pred=predict_profiles(qp,geo);target={}
    for w,(ok,_,y) in zip((10,20),t.masks):
     if len(geo['scales'][w]['ids'])!=sum(ok):break
     yy=T(y[ok]);ix=geo['scales'][w]['slope'];target[w]=yy,yy[ix+1]-yy[ix]
    if len(target)<2:break
    u,b=struct_terms(pred,target)
    r=t.r;m=t.wt*qp.double();m=m*r.sum()/m.sum()
    vals.append(.5*(u*alpha[h]+b*beta[h])+gamma[h]*(torch.xlogy(r,r)-r*m.log()-r+m).sum())
   if len(vals)==len(ts):err.append(float(abs(torch.stack(vals).mean()-ls[h])))
 assert max(err)<2.e-5,err
 return err
def fit(st,c):
 global master,ctx,alpha,beta,gamma,pins,allowed,opened,normal
 configure();pins=J(D/'DATA.json');assert pins['source']==sha(M/'LOCK.json') and pins['plan']==sha(O/'adapt_design.md') and pins['roster']==sha(D/'roster.json')
 allowed=set();opened=set();guard(st,c)
 name=st+'_'+c;seq=[tuple(r) for r in J(D/'roster.json')[name]]
 assert seq==roster(st,c)and all(k!=c for k,b in seq)
 nets,h=read_models(lock['weights'],M,ARMS,'cuda')
 params,_=stack_module_state([Net(nets[key])for key in SPEC])
 master=Net(model(7).cuda())
 contexts={k:fold(k)for k in FOLDS};ctx={k:v[1]for k,v in contexts.items()}
 scal=[]
 for arm,s,k in SPEC:
  cfg=contexts[k][0];w,d,e=cfg['structure_used'];scal.append([w/d,w/e,cfg['pixel_scale'][LOSSES[1]] if arm=='BlockShape' else 0.])
 alpha,beta,gamma=T(np.array(scal)).T
 normal={j:inputdata(st,j)for j in CH};a=normal[c]
 a.edges=T(a.pp);a.avail=T(a.av);a.data={k:(T(normalized(a.x,ctx[k])),T(ctx[k]['log_cpm'][a.d].astype('f')))for k in FOLDS}
 frozen=replay(params,a,True)
 f=M/(name+'.npz');assert sha(f)==lock['predictions'][f.name]
 with np.load(f)as z:zeroerr=max(float(abs(pred-z[key]).max())for key,pred in frozen.items())
 print('checkpoint verification',name,zeroerr,flush=True);assert zeroerr<2e-5
 bank={};prog=sha(Path(__file__))
 for tag,n in budgets.items():
  start=time.time();out=D/'fits'/name/tag;out.mkdir(parents=True,exist_ok=True);rec=out/'done.json'
  if rec.exists():
   a1=J(rec);assert a1['train']==prog and a1['data']==sha(D/'DATA.json')and a1['weights']==sha(out/'states.pt') and a1['pred']==sha(out/'pred.npz');continue
  checks.clear();ls=seq[:n]
  allowed={D/'labels'/f'{st}_{j}_{b}.npz' for j,b in ls};assert opened.issubset(allowed)
  for j,b in ls:
   if (j,b)not in bank:bank[j,b]=makeblock(st,j,b,normal[j])
  assert opened==allowed
  ts=[bank[k] for k in ls]
  ratio=sum(t.count for t in ts)/sum(t.template for t in ts)
  assert np.isfinite(ratio).all() and min(ratio)>0
  p={k:v.detach().clone().requires_grad_() for k,v in params.items()}
  opt=torch.optim.AdamW(p.values(),lr=3.e-4,weight_decay=.01,fused=True)
  order=schedule(len(ts));assert set(order.ravel())==set(range(len(ts)))
  log=[]
  for step,ids in enumerate(order):
   batch0=[ts[i]for i in ids]
   args,idx,mask,tar=batch(batch0);opt.zero_grad(set_to_none=True)
   q=forward(p,*args);obj=lossfn(q,batch0,idx,mask,tar)
   if step==0:diff=proofcheck(batch0,p,q,obj)
   obj.sum().backward()
   norms=torch.stack([v.grad.reshape(m,-1).square().sum(1) for v in p.values()]).sum(0).sqrt()
   clip=(1./(norms+1.e-6)).clamp_max(1)
   for v in p.values():v.grad.mul_(clip.reshape((m,)+(1,)*(v.ndim-1)))
   opt.step()
   log.append(torch.stack((obj.detach(),norms.detach())))
   if step in [0,47,95]:print(name,tag,step+1,round(time.time()-start,1),float(obj.mean().detach()),flush=True)
  log=torch.stack(log).cpu().numpy();err=float(torch.stack(checks).max())
  assert err<1.e-8 and np.isfinite(log).all() and np.all(np.max(log[:,1],axis=0)>0)
  f=out/'states.pt';torch.save({k:v.detach().cpu()for k,v in p.items()},f)
  p2=torch.load(f,map_location='cuda',weights_only=True)
  assert all(torch.equal(v,p2[k]) for k,v in p.items())
  change={k:(p2[k]-v).flatten(1).norm(dim=1).tolist()for k,v in params.items()}
  for group in ('encoder','decoder','profile_head'):
   assert np.stack([v for k,v in change.items()if group in k]).sum(0).min()>0
  pred=replay(p2,a);pred['distance']=a.T*ratio[bands(a.d)]
  np.savez(out/'pred.npz',**pred)
  write(rec,dict(name=name,budget=tag,spec=SPEC,train=prog,data=sha(D/'DATA.json'),start=start,end=time.time(),roster=ls,schedule=order.tolist(),reference_centers=[t.zero for t in ts],access=sorted(f.name for f in opened),counts=int(round(sum(t.count.sum()*pins['labels'][st+'_'+t.chrom]['depth']for t in ts))),pairs=sum(t.n for t in ts),weights=sha(f),pred=sha(out/'pred.npz'),zeroerr=zeroerr,proof=diff,balance=err,change=change,trace=log.tolist(),ratio=ratio.tolist()))
  print('locked',name,tag,len(ts),err,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 fit(sys.argv[1],sys.argv[2])

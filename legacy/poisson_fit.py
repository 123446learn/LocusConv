"""Split weighted Poisson divergence into a profiled loss and a margin loss."""
from pathlib import Path
import argparse,time
import numpy as np,torch
from model import model,Balanced,struct_terms,LOSSES,profiles
from study import DEV,FOLDS,SEEDS,ROOT,HERE,configure,allow_one_fold,fold,fit_set,verified,sha,write,J,statehash
from fit import metric,replay,terms
ARMS=['Profiled','Margins','Recombined']
def attach(t,device):
    p=t.geo['ij'].cpu().numpy()
    A=np.zeros((len(p),100));A[np.arange(len(p))[:,None],p]=1.
    A=A[:,A.any(axis=0)]
    assert A.shape[1]==t.U.shape[1]
    t.A=torch.as_tensor(A.copy(order='C'),device=device)
    t.ex=t.exposure.double().mean()*t.wt
    t.r=t.counts.double().mean(1)*t.wt
    t.totals=t.A.T@t.r
    assert float(t.totals.min())>0
def kl(p,q):
    return (torch.xlogy(p,p)-p*q.log()-p+q).sum()
@torch.no_grad()
def profile(m,t):
    # Solve A' [m exp(A a)] = A' r in log coordinates using damped scaling and Newton steps.
    A,y=t.A,t.totals
    a=torch.zeros_like(y)
    for _ in range(24):
        u=m*torch.exp(A@a)
        a=a+.5*torch.log(y/(A.T@u))
    for _ in range(18):
        u=m*torch.exp(A@a);v=A.T@u-y
        if float(abs(v/y).max())<1.e-12:break
        H=A.T@(u[:,None]*A)
        a=a-torch.linalg.solve(H,v).clamp(-1.,1.)
    scale=torch.exp(A@a)
    return scale
def decompose(m,t):
    # The minimizing nuisance parameter is held fixed in backpropagation by the envelope theorem.
    u=m*profile(m,t)
    x=kl(t.r,u);total=kl(t.r,m)
    y=total-x
    with torch.no_grad():
        other=kl(u,m)
        checks=torch.stack([abs((t.A.T@u-t.totals)/t.totals).max(),abs(other-y)/(1+total),
            abs(t.A.T@(u-t.r)).max(),x,y])
    return x,y,u,checks
def one(net,node,t,arm,cal,debug=False):
    eta=net(net.encoder(node),t.ij,t.x,t.base,t.ok)
    q=eta.exp()
    u,v=struct_terms(profiles(q,t.geo),t.target)
    a,d,c=cal['structure_used']
    ls=a*(.5*u/d+.5*v/c)
    m=t.ex*q.double()
    x,y,z,diag=decompose(m,t)
    selected={'Profiled':x,'Margins':y,'Recombined':x+y}[arm]
    total=ls+cal['pixel_scale'][LOSSES[1]]*selected
    if debug:return total,diag,eta,ls,m,x,y,z,u,v,selected
    return total,diag
@torch.no_grad()
def measure(net,train,arm,cal,step):
    def values(node,t):
        loss,_,_,ls,_,p,q,_,u,v,w=one(net,node,t,arm,cal,True)
        return torch.stack([loss,w,u,v,p,q])
    batch=torch.stack([torch.stack([values(node,t) for t in ts]).mean(0) for node,ts in train]).mean(0)
    assert torch.isfinite(batch).all()
    return dict(step=step,**dict(zip(('reference_sum','pixel','profile','slope','profiled_kl','margin_kl'),batch.cpu().tolist())))
def inspect(net,train,cal):
    stats=[];scale=cal['pixel_scale'][LOSSES[1]]
    for node,ts in train:
        for t in ts:
            old=terms(net,node,t,'Poisson',cal)
            ref=torch.autograd.grad(old[-1],old[4])[0].double()
            oldsum=torch.autograd.grad(terms(net,node,t,'Poisson',cal)[0],list(net.parameters()))
            loss,diag,eta,ls,m,x,y,z,_,_,_=one(net,node,t,'Recombined',cal,True)
            gx=torch.autograd.grad(x,eta,retain_graph=True)[0].double()
            gy=torch.autograd.grad(y,eta,retain_graph=True)[0].double()
            new=torch.autograd.grad(loss,list(net.parameters()))
            with torch.no_grad():
                error=lambda a,b:float((a-b).norm()/b.norm().clamp_min(1e-12))
                same_grad=error(torch.cat([item.flatten() for item in new]),torch.cat([item.flatten() for item in oldsum]))
                e1=error(gx,z-t.r);e2=error(gy,m-z);e3=error(scale*(gx+gy),ref)
                a=torch.sin(torch.arange(t.A.shape[1],device=m.device,dtype=m.dtype))*.35
                u=m*torch.exp(t.A@a)
                p,q,b,qa=decompose(u,t)
                err=abs(float(p-x))
                direct=abs(float(q-kl(b,u)))
                d=torch.cos(torch.arange(len(m),device=m.device,dtype=m.dtype)*.331)
                eps=.0001
                plus=decompose(m*torch.exp(eps*d),t)
                minus=decompose(m*torch.exp(-eps*d),t)
                diff=max(abs(float((plus[i]-minus[i])/(2*eps)-g@d)) for i,g in enumerate([z-t.r,m-z]))
                row=dict(chrom=t.c,block=t.block,n=len(m),relative_min_margin=float(t.totals.min()),
                    profiled_error=e1,margin_error=e2,rebuilt_lograte_error=e3,parameter_error=same_grad,
                    loss_invariance=err,rate_invariance=error(b,z),pythagorean=direct,directional_error=diff,
                    marginal_error=float(diag[0]))
                assert max(e1,e2,e3,same_grad)<1.e-6 and max(err,direct,diff,float(diag[:3].max()),row['rate_invariance'])<1.e-7,row
                row['projection_error']=max(direct,diff)
                stats.append(row)
    return stats
def run(k,arms,seeds,device,outdir,audit_only):
    configure()
    outdir=outdir.resolve();outdir.mkdir(parents=True,exist_ok=True)
    opened=allow_one_fold(k,outdir)
    hashes={f:sha(HERE/f) for f in ('fit.py','poisson_fit.py','model.py','study.py')}
    cal,ctx=fold(k)
    train=[fit_set(k,c,device,cal,ctx) for c in DEV]
    for node,ts in train:
        for t in ts:attach(t,device)
    if audit_only or not (outdir/'preflight.json').exists():
        initial=model(7).to(device)
        assert statehash(initial)==next(x['initial_hash'] for x in cal['reference'] if x['seed']==7)
        tests=inspect(initial,train,cal)
        write(outdir/'preflight.json',dict(k=k,sources=hashes,measurements=tests,access=sorted(opened)))
        print('Verified',k,len(tests),max(x['projection_error'] for x in tests),flush=True)
    else:
        assert J(outdir/'preflight.json')['sources']==hashes
    if audit_only:return
    for sd in seeds:
        f=verified(f'data/fold{k}/order_{sd}.npy')
        ref=next(x for x in cal['reference'] if x['seed']==sd)
        assert ref['schedule_sha256']==sha(f)
        schedule=np.load(f)
        for arm in arms:
            name=f'{arm}_s{sd}';record=outdir/(name+'.json');weights=outdir/(name+'.pt')
            if record.exists():
                r=J(record)
                assert r['sources']==hashes and r['weights']==sha(weights)
                print('verified',k,name,flush=True)
                continue
            net=model(sd).to(device);assert statehash(net)==ref['initial_hash']
            opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
            t0=time.perf_counter();trace=[];grads=[];checks=[]
            for step in range(361):
                if step%120==0:
                    net.eval()
                    trace.append(measure(net,train,arm,cal,step))
                if step==360:break
                net.train();opt.zero_grad(set_to_none=True)
                values=[one(net,n,ts[schedule[step,j]],arm,cal) for j,(n,ts) in enumerate(train)]
                loss=torch.stack([x[0] for x in values]).mean()
                checks.extend([x[1] for x in values])
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if not torch.isfinite(loss):raise ValueError((name,k,step))
                if step%30==0 or step==359:grads.append([step,float(norm)])
                if step==359:assert all(p.grad is not None for p in net.parameters())
                opt.step()
            diag=torch.stack(checks).cpu().numpy()
            assert diag.shape==(720,5) and np.isfinite(diag).all() and diag[:,:3].max()<1.e-8 and diag[:,3:].min()>-1.e-9
            net.eval();torch.save(net.state_dict(),weights)
            other=model(sd).to(device);other.load_state_dict(torch.load(weights,map_location=device,weights_only=True));other.eval()
            assert torch.equal(replay(net,train),replay(other,train))
            sec=time.perf_counter()-t0
            write(record,dict(k=k,seed=sd,arm=arm,device=str(device),elapsed_seconds=sec,steps=360,sources=hashes,
                initial_hash=ref['initial_hash'],final_hash=statehash(net),weight_replay_max_error=0.,
                weights=sha(weights),order=sha(f),trace=trace,grad_norm=grads,opened=sorted(opened),
                max_error=diag[:,:3].max(0).tolist(),min_value=diag[:,3:].min(0).tolist()))
            print('saved',k,name,round(sec,1),flush=True)
    write(outdir/'run_access.json',dict(k=k,opened=sorted(opened),sources=hashes,finished=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',required=True,type=int,choices=FOLDS)
    p.add_argument('--arm',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'poisson_retrained')
    p.add_argument('--check',action='store_true')
    a=p.parse_args();run(a.fold,a.arm,a.seed,a.device,a.out/f'fold{a.fold}',a.check)

"""Matched follow-up controls. Operates exclusively on one frozen fitting fold per process."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from study import ROOT,HERE,configure,allow_one_fold,fold,verified,statehash,sha,write,J,fit_set,DEV,FOLDS,SEEDS,COHORTS
from model import model,LOSSES,Balanced,struct_terms
from poisson_fit import attach,profile,kl
from profile_fit import structural
from fit import replay
ARMS=['PoisQ','UnitRaw','UnitWeight']
FILES=['model.py','fit.py','profile_fit.py','poisson_fit.py','study.py','objective_fit.py']

def scale(v,t):
    return Balanced.apply(v,t.geo['ij'],100,t.geo['valid'])
def project(g,t):
    return g-t.U@(t.U.T@g)
def init_terms(t,net,nodes):
    eta=net(net.encoder(nodes),t.ij,t.x,t.base,t.ok)
    assert torch.equal(eta,t.base)
    r=eta.detach().double().requires_grad_()
    with torch.no_grad():
        t.ref={'UnitRaw':scale(t.y.double(),t),'UnitWeight':scale(t.r,t)}
        m=t.ex*r.exp();g=m*profile(m,t)-t.r
        raw=project(m-t.r,t)
        v=torch.sin(torch.arange(len(r),device=r.device,dtype=r.dtype)*.081)
        z=t.A@torch.sin(torch.arange(t.A.shape[1],device=r.device,dtype=r.dtype)*.51)
        diag={'chrom':t.c,'block':t.block,'n':len(r),'n_active':t.A.shape[1],'pair_norm2':float(g@g),
              'PoisQ_endpoint':float((t.A.T@raw).abs().max()),'pois_q_norm2':float(raw@raw)}
        assert diag['PoisQ_endpoint']<1e-9
    for a in ARMS[1:]:
        y=t.ref[a]
        fact=t.ex if a=='UnitWeight' else 1.
        def pred(h):return scale(h.exp()*fact,t)
        x=pred(r)
        loss=kl(y,x)
        grad=torch.autograd.grad(loss,r)[0]
        with torch.no_grad():
            err=(grad-(x-y)).norm()/grad.norm()
            eps=1e-4
            delta=(kl(y,pred(r+eps*v))-kl(y,pred(r-eps*v)))/(2*eps)
            diff=abs(delta-grad@v)
            inv=(pred(r+z)-x).abs().max()
            margin=max(abs(t.A.T@y-1).max(),abs(t.A.T@x-1).max())
            assert max(err,diff,inv,margin)<1.e-7,(a,t.c,t.block,err,diff,inv,margin)
            diag.update({a+'_grad':float(err),a+'_fd':float(diff),a+'_invariance':float(inv),
                         a+'_marginal':float(margin),a+'_norm2':float(grad@grad)})
    return diag

def init(train,cal,device):
    net=model(7).to(device)
    assert statehash(net)==next(q for q in cal['reference'] if q['seed']==7)['initial_hash']
    diag=[]
    for n,blocks in train:
        for t in blocks:
            attach(t,device)
            diag.append(init_terms(t,net,n))
    def avg(key):return float(np.mean([np.mean([d[key] for d in diag if d['chrom']==c]) for c in DEV]))
    coeff={'PoisQ':1.}
    for a in ARMS[1:]:coeff[a]=float(np.sqrt(avg('pair_norm2')/avg(a+'_norm2')))
    return diag,coeff

def batch(net,n,t,arm,cal,coef):
    eta=net(net.encoder(n),t.ij,t.x,t.base,t.ok)
    q=eta.exp()
    z=scale(q,t)
    v,g=structural(z,t)
    a,b,c=cal['structure_used']
    ls=a*.5*(v/b+g/c)
    if arm=='PoisQ':
        with torch.no_grad():
            m=t.ex*q.double()
            projected=project(m-t.r,t)
            error=(t.A.T@projected).abs().max()
        x=kl(t.r,m)+((eta-eta.detach()).double()*projected).sum()
    else:
        p=z if arm=='UnitRaw' else scale(t.ex*q.double(),t)
        x=kl(t.ref[arm],p)
        with torch.no_grad():error=abs(t.A.T@p-1).max()
    loss=ls+(cal['pixel_scale'][LOSSES[1]]*coef[arm])*x
    return loss,x,v,g,error

@torch.no_grad()
def monitor(net,train,arm,cal,coef,step):
    ret=torch.stack([torch.stack([torch.stack(batch(net,n,t,arm,cal,coef)) for t in ts]).mean(0) for n,ts in train]).mean(0)
    assert torch.isfinite(ret).all()
    return dict(step=step,**dict(zip(['reference','pixel','profile','slope','residual'],ret.tolist())))

def run(k,device,outdir,arms,seeds,check):
    configure()
    outdir=outdir.resolve();outdir.mkdir(parents=True,exist_ok=True)
    log=allow_one_fold(k,outdir)
    cfg,ctx=fold(k)
    sources={f:sha(HERE/f) for f in FILES}
    train=[fit_set(k,c,device,cfg,ctx) for c in DEV]
    diag,coefs=init(train,cfg,device)
    receipt=dict(k=k,sources=sources,device=device,weights=coefs,measurements=diag,opened=sorted(log))
    pre=outdir/'preflight.json'
    if pre.exists():
        prev=J(pre)
        assert prev['sources']==sources
        assert all(abs(prev['weights'][a]-coefs[a])<1e-7*coefs[a] for a in ARMS)
    else:write(pre,receipt)
    print('fold',k,'calibration',coefs,'blocks',len(diag),flush=True)
    if check:return
    for seed in seeds:
        ref=next(q for q in cfg['reference'] if q['seed']==seed)
        order=verified(f'data/fold{k}/order_{seed}.npy')
        assert sha(order)==ref['schedule_sha256']
        rows=np.load(order)
        for arm in arms:
            path=outdir/f'{arm}_s{seed}.pt';out=path.with_suffix('.json')
            if out.is_file():
                rec=J(out);assert rec['sources']==sources and rec['weights']==sha(path)
                print('verified',k,path.name,flush=True)
                continue
            net=model(seed).to(device)
            assert statehash(net)==ref['initial_hash']
            opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
            t0=time.perf_counter()
            trace=[];grads=[];checks=[]
            for i in range(361):
                if i%120==0:trace.append(monitor(net.eval(),train,arm,cfg,coefs,i))
                if i==360:break
                net.train();opt.zero_grad(set_to_none=True)
                z=[batch(net,n,ts[rows[i,j]],arm,cfg,coefs) for j,(n,ts) in enumerate(train)]
                ls=torch.stack([v[0] for v in z]).mean()
                checks.extend([v[-1] for v in z])
                ls.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                assert torch.isfinite(ls)
                if i%30==0 or i==359:grads.append([i,float(norm)])
                if i==359:assert all(p.grad is not None for p in net.parameters())
                opt.step()
            error=float(torch.stack(checks).max())
            assert error<1e-8 and len(checks)==720 and len(grads)==13
            net.eval();torch.save(net.state_dict(),path)
            other=model(seed).to(device)
            other.load_state_dict(torch.load(path,map_location=device,weights_only=True));other.eval()
            assert torch.equal(replay(net,train),replay(other,train))
            sec=time.perf_counter()-t0
            write(out,dict(k=k,seed=seed,arm=arm,device=device,steps=i,sources=sources,coefs=coefs,
                        initial_hash=ref['initial_hash'],final_hash=statehash(net),order=sha(order),weights=sha(path),
                        elapsed_seconds=sec,trace=trace,grad_norm=grads,weight_replay_max_error=0.,opened=sorted(log),max_error=error))
            print('completed',k,seed,arm,round(sec,2),'s',flush=True)
    write(outdir/'access.json',dict(k=k,sources=sources,access=sorted(log),stamp=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold',required=True,type=int,choices=FOLDS)
    p.add_argument('--arm',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'objective_retrained')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    run(a.fold,a.device,a.out/f'fold{a.fold}',a.arm,a.seed,a.check)

"""Test nested Poisson terms on matched, previously prepared training slices."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from study import ROOT,HERE,configure,allow_one_fold,fold,verified,statehash,sha,write,J,fit_set,DEV,FOLDS,SEEDS
from model import model,LOSSES,struct_terms,profiles
from poisson_fit import attach,profile,kl
from fit import replay
ARMS=['BinShare','BlockTotal','BlockShape','PairTotal']
FILES=['model.py','fit.py','poisson_fit.py','study.py','nested_fit.py']
def components(m,t):
    # Each profiled value differentiates with the fitted multiplier held fixed.
    with torch.no_grad():
        s=t.r.sum()/m.sum()
        scale=profile(m,t)
    v=m*s
    u=m*scale
    p=kl(t.r,u)
    pattern=kl(t.r,v)
    total=kl(t.r,m)
    b=pattern-p
    a=total-pattern
    with torch.no_grad():
        direct_b=kl(u,v)
        direct_a=kl(v,m)
        err=torch.stack([abs(t.A.T@u/t.totals-1).max(),abs(v.sum()/t.r.sum()-1),
                         abs(b-direct_b)/(1+total),abs(a-direct_a)/(1+total),
                         abs(direct_a-kl(t.r.sum(),m.sum()))/(1+total),
                         abs(p+direct_b+direct_a-total)/(1+total),(-torch.stack([p,b,a]).min()).clamp_min(0)]).max()
    return p,b,a,pattern,total,u,v,err
def options(p,b,a,pattern):
    return dict(BinShare=b,BlockTotal=a,BlockShape=pattern,PairTotal=p+a)
def init_terms(t,net,nodes):
    eta=net(net.encoder(nodes),t.ij,t.x,t.base,t.ok)
    assert torch.equal(eta,t.base)
    r=eta.detach().double().requires_grad_()
    m=t.ex*r.exp()
    p,b,a,pattern,total,u,v,err=components(m,t)
    vals=[p,b,a,pattern,p+a]
    gg=[u-t.r,v-u,m-v,v-t.r,(u-t.r)+(m-v)]
    names=['Profiled','BinShare','BlockTotal','BlockShape','PairTotal']
    out={'chrom':t.c,'block':t.block,'n':len(r),'n_active':t.A.shape[1],'identity':float(err)}
    dv=torch.cos(torch.arange(len(r),device=r.device,dtype=r.dtype)*.331)
    eps=1.e-4
    with torch.no_grad():
        def changed(d):
            p1,b1,a1,c1,_,_,_,err1=components(m*d.exp(),t)
            assert err1<1.e-8
            return [p1,b1,a1,c1,p1+a1]
        plus=changed(dv*eps)
        minus=changed(-dv*eps)
        shift=changed(torch.full_like(r,.31))
        assert max(float(abs(shift[j]-vals[j])) for j in [0,1,3])<1.e-8
    grads=[]
    for j,(name,loss,check) in enumerate(zip(names,vals,gg)):
        grad=torch.autograd.grad(loss,r,retain_graph=True)[0]
        grads.append(grad)
        with torch.no_grad():
            fd=abs((plus[j]-minus[j])/(2*eps)-dv@grad)
            rel=(grad-check).norm()/check.norm().clamp_min(1.e-12)
            assert max(err,fd,rel)<1.e-7,(t.c,t.block,name,err,fd,rel)
            out.update({name+'_fd':float(fd),name+'_grad':float(rel),name+'_value':float(loss),name+'_norm':float(grad.norm())})
    ref=torch.autograd.grad(total,r)[0]
    out['sum_error']=float((sum(grads[:3])-ref).norm()/ref.norm().clamp_min(1e-12))
    assert out['sum_error']<1e-9
    return out

def init(train,cal,device):
    net=model(7).to(device)
    assert statehash(net)==next(q for q in cal['reference'] if q['seed']==7)['initial_hash']
    diag=[]
    for n,blocks in train:
        for t in blocks:
            attach(t,device)
            diag.append(init_terms(t,net,n))
    return diag,dict.fromkeys(ARMS,1.)

def batch(net,n,t,arm,cal,coef):
    eta=net(net.encoder(n),t.ij,t.x,t.base,t.ok)
    q=eta.exp()
    v,g=struct_terms(profiles(q,t.geo),t.target)
    a,b,c=cal['structure_used']
    ls=a*(.5*v/b+.5*g/c)
    p,share,block,shape,total,_,_,error=components(t.ex*q.double(),t)
    x=options(p,share,block,shape)[arm]
    loss=ls+cal['pixel_scale'][LOSSES[1]]*x
    return loss,x,v,g,p,share,block,total,error

@torch.no_grad()
def monitor(net,train,arm,cal,coef,step):
    ret=torch.stack([torch.stack([torch.stack(batch(net,n,t,arm,cal,coef)) for t in ts]).mean(0) for n,ts in train]).mean(0)
    assert torch.isfinite(ret).all()
    return dict(step=step,**dict(zip(['reference','pixel','profile','slope','pair_loss','share_loss','block_loss','joint_loss','residual'],ret.tolist())))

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
    p.add_argument('--out',type=Path,default=ROOT/'nested_retrained')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    run(a.fold,a.device,a.out/f'fold{a.fold}',a.arm,a.seed,a.check)

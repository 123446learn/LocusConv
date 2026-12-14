"""Fixed profile-space interventions. All projections act on the auxiliary log-rate gradient."""
from pathlib import Path
import argparse,time
import numpy as np,torch
from model import model,Balanced,struct_terms,LOSSES
from study import DEV,FOLDS,SEEDS,ROOT,HERE,configure,allow_one_fold,fold,fit_set,verified,sha,write,J,statehash
from fit import metric,replay,terms
ARMS=['Window','Hidden','WindowNorm','HiddenNorm','ShamWindow','ShamHidden']
def attach(t,device):
    p=t.geo['ij'].cpu().numpy()
    n=len(p)
    A=np.zeros((n,100));A[np.arange(n)[:,None],p]=1.
    A=A[:,A.any(axis=0)]
    assert A.shape[1]==t.U.shape[1]
    rng=np.random.default_rng(261213+int(t.c[3:])*1000+t.block)
    ix=np.arange(n)
    d=np.diff(p,axis=1).ravel()
    for sep in np.unique(d):
        sub=np.flatnonzero(d==sep);ix[sub]=rng.permutation(sub)
    ten=lambda x:torch.as_tensor(x,device=device)
    A=ten(A.copy(order='C'))
    t.A=A;t.perm=ten(ix)
    assert torch.equal(t.U[t.perm],t.random)
    t.R=torch.cat([w['R'] for w in t.geo['scales'].values()])
    # The Helmert contrast rows are an orthonormal basis for centered readouts.
    from scipy.linalg import helmert,block_diag
    t.C=ten(block_diag(*[helmert(len(w['R'])) for w in t.geo['scales'].values()]))
    assert torch.allclose(t.C@t.C.T,torch.eye(len(t.C),device=device,dtype=torch.float64))
def structural(b,t):
    out={}
    for w,a in t.geo['scales'].items():
        curve=torch.log2((a['R']@b).clamp_min(1e-12));curve=curve-curve.mean()
        s=a['slope'];out[w]=(curve,curve[s+1]-curve[s])
    return struct_terms(out,t.target)
@torch.no_grad()
def jac(b,t):
    m=t.R@b
    a=t.R*b[None,:]
    H=t.A.T@(t.A*b[:,None])
    # H x = A' D R'. This avoids any edge-by-edge Jacobian allocation.
    x=torch.linalg.solve(H,(a@t.A).T)
    return t.C@((a-(x.T@t.A.T)*b[None,:])/(m[:,None]*np.log(2)))
@torch.no_grad()
def subspace(G,t,sham):
    if not sham:return G
    z=G[:,t.perm]
    return z-(z@t.U)@t.U.T
@torch.no_grad()
def send(g,V,t,arm):
    pair=g-t.U@(t.U.T@g)
    # V has as many rows as independent profile contrasts. Check every solve.
    gram=V@V.T
    L=torch.linalg.cholesky(gram)
    rhs=V@pair
    sol=torch.cholesky_solve(rhs[:,None],L)[:,0]
    window=V.T@sol
    hidden=pair-window
    h=window if 'Window' in arm else hidden
    equal=arm.startswith('Sham') or arm.endswith('Norm')
    ref=pair.norm().clamp_min(1e-30)
    out=h*(ref/h.norm().clamp_min(1e-30)) if equal else h
    norms=V.norm()*ref
    vals=torch.stack([(V@hidden).norm()/norms,
        (t.U.T@window).norm()/ref,abs(hidden@window)/ref**2,
        torch.abs(out.norm()/ref-1) if equal else out.new_tensor(0.),
        torch.diagonal(L).min(),(window@window)/ref**2,(pair@pair)/(g@g)])
    return out,vals
def one(net,node,t,arm,cal,debug=False):
    eta=net(net.encoder(node),t.ij,t.x,t.base,t.ok)
    q=eta.exp()
    b=Balanced.apply(q,t.geo['ij'],100,t.geo['valid'])
    u,v=structural(b,t)
    a,d,c=cal['structure_used']
    ls=a*(.5*u/d+.5*v/c)
    with torch.no_grad():
        mu=q.double()[:,None]*t.exposure.double()[None,:]
        g=((mu-t.counts)/(1+t.alpha[:,None]*mu)).mean(1)*t.wt*cal['pixel_scale'][LOSSES[2]]
        G=jac(b,t)
        V=subspace(G,t,arm.startswith('Sham'))
        flow,diag=send(g,V,t,arm)
    res=ls+((eta-eta.detach()).double()*flow).sum()
    if debug:return res,diag,eta,ls,g,flow,V,G,b
    return res,diag
def inspect(m,train,cal):
    stats=[]
    for node,blocks in train:
        for t in blocks:
            old=terms(m,node,t,'Full',cal)
            h=torch.autograd.grad(old[-2],old[4])[0].double()
            edge=t.geo['ij'].cpu().numpy()
            R=t.R.cpu().numpy();U=t.U.cpu().numpy();A=t.A.cpu().numpy()
            for sham in [False,True]:
                arms=[x for x in ARMS if x.startswith('Sham')==sham]
                a,_,eta,ls,g,flow,V,G,b=one(m,node,t,arms[0],cal,True)
                assert torch.equal(ls,old[-2])
                # Independent construction using centering rather than Helmert contrasts.
                z=b.detach().cpu().numpy();W=A*z[:,None]
                raw=((R*z[None,:]-(R@W)@np.linalg.solve(A.T@W,W.T))/((R@z)[:,None]*np.log(2)))
                k=len(t.geo['scales'][10]['R'])
                for mat in [raw[:k],raw[k:]]:mat-=mat.mean(0,keepdims=True)
                if sham:
                    raw=raw[:,t.perm.cpu().numpy()];raw=raw-(raw@U)@U.T
                _,sv,vecs=np.linalg.svd(raw,full_matrices=False)
                rank=int((sv>sv[0]*1e-9).sum())
                assert rank==len(V)
                vecs=vecs[:rank];g=g.cpu().numpy()
                pair=g-U@(U.T@g);w=vecs.T@(vecs@g)
                for arm in arms:
                    loss,diag,eta,ls,gr,source,V,G,b=one(m,node,t,arm,cal,True)
                    want=w if 'Window' in arm else pair-w
                    if arm.startswith('Sham') or arm.endswith('Norm'):
                        want=want*(np.linalg.norm(pair)/np.linalg.norm(want))
                    diff=np.linalg.norm(source.cpu().numpy()-want)/np.linalg.norm(want)
                    targeted=h+source
                    actual=torch.autograd.grad(loss,eta)[0].double()
                    backward=float((actual-targeted).norm()/targeted.norm())
                    assert diff<1.e-8 and backward<1.e-6 and float(diag[:4].max())<1.e-8 and float(diag[4])>0
                    stats.append(dict(chrom=t.c,block=t.block,arm=arm,n=len(g),rank=rank,relative_smin=float(sv[rank-1]/sv[0]),
                        projection_error=float(diff),backward_error=backward,diagnostic_max=float(diag[:4].max())))
    return stats
def run(k,arms,seeds,device,outdir,audit_only):
    configure()
    outdir=outdir.resolve();outdir.mkdir(parents=True,exist_ok=True)
    opened=allow_one_fold(k,outdir)
    hashes={f:sha(HERE/f) for f in ('fit.py','profile_fit.py','model.py','study.py')}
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
                    trace.append(metric(net,train,'Full',cal,step))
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
            assert diag.shape==(720,7) and np.isfinite(diag).all() and diag[:,:4].max()<1.e-7 and diag[:,4].min()>0
            net.eval();torch.save(net.state_dict(),weights)
            other=model(sd).to(device);other.load_state_dict(torch.load(weights,map_location=device,weights_only=True));other.eval()
            assert torch.equal(replay(net,train),replay(other,train))
            sec=time.perf_counter()-t0
            write(record,dict(k=k,seed=sd,arm=arm,device=str(device),elapsed_seconds=sec,steps=360,sources=hashes,
                initial_hash=ref['initial_hash'],final_hash=statehash(net),weight_replay_max_error=0.,
                weights=sha(weights),order=sha(f),trace=trace,grad_norm=grads,opened=sorted(opened),
                min_cholesky=float(diag[:,4].min()),aux_residuals=diag[:,:4].max(0).tolist(),
                window_share=diag[:,5].reshape(12,60).mean(1).tolist(),pair_share=diag[:,6].reshape(12,60).mean(1).tolist()))
            print('saved',k,name,round(sec,1),flush=True)
    write(outdir/'run_access.json',dict(k=k,opened=sorted(opened),sources=hashes,finished=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',required=True,type=int,choices=FOLDS)
    p.add_argument('--arm',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'profile_retrained')
    p.add_argument('--check',action='store_true')
    a=p.parse_args();run(a.fold,a.arm,a.seed,a.device,a.out/f'fold{a.fold}',a.check)

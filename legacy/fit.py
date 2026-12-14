"""Locked training protocol. Project only the auxiliary loss in edge log-rate coordinates."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from model import model,profiles,struct_terms,unit_loss,LOSSES,Balanced
from study import DEV,FOLDS,SEEDS,ROOT,ALL,EXTRA,HERE,configure,allow_one_fold,fold,fit_set,verified,sha,write,J,statehash

def parts(g,U):
    ends=U@(U.T@g)
    return g-ends,ends

def route(g,t,arm):
    basis=t.random if arm.startswith('Rand') else t.U
    pair,end=parts(g,basis)
    x=pair if 'Pair' in arm else end
    if arm.startswith('Rand') or arm.endswith('Norm'):
        x=x*(g.norm()/x.norm().clamp_min(1.e-30))
    return x

def terms(net,node,t,arm,cal,project=True):
    eta=net(net.encoder(node),t.ij,t.x,t.base,t.ok)
    q=eta.exp()
    y=profiles(q,t.geo);u,v=struct_terms(y,t.target)
    a,b,c=cal['structure_used']
    structural=a*(.5*u/b+.5*v/c)
    kind=LOSSES[0 if arm=='MSE' else 1 if arm=='Poisson' else 2]
    pixel=(unit_loss(q,t.y,t.counts,t.exposure,t.alpha,kind)*t.wt).sum()
    score=cal['pixel_scale'][kind]*pixel
    if arm=='Off':
        total=structural
    elif arm in ('Full','MSE','Poisson') or not project:
        total=structural+score
    else:
        # Analytic d L_count / d log q, averaged over libraries. No derivative through the intervention.
        with torch.no_grad():
            mu=q.double()[:,None]*t.exposure.double()[None,:]
            g=((mu-t.counts)/(1+t.alpha[:,None]*mu)).mean(1)*t.wt*cal['pixel_scale'][kind]
            flow=route(g,t,arm)
        # The value reports the unmodified loss. The count gradient uses the designated projection.
        total=structural+score.detach()+((eta-eta.detach()).double()*flow).sum()
    return total,pixel,u,v,eta,structural,score

def inspect(net,train,cal):
    """Check orbit invariance and differentials on every fitting block."""
    stats=[]
    for node,ts in train:
        for t in ts:
            loss,pix,prof,slo,e,ls,lc=terms(net,node,t,'Full',cal)
            ref=torch.autograd.grad(lc,e,retain_graph=True)[0].double()
            h=torch.autograd.grad(ls,e)[0].double()
            with torch.no_grad():
                mu=e.exp().double()[:,None]*t.exposure.double()[None,:]
                g=((mu-t.counts)/(1+t.alpha[:,None]*mu)).mean(1)*t.wt*cal['pixel_scale'][LOSSES[2]]
                pair,end=parts(g,t.U)
                z=e.double()
                ii,jj=t.geo['ij'].T
                a=.3*torch.sin(torch.arange(100,device=e.device,dtype=torch.float64))
                def bal(logv):
                    return Balanced.apply(logv.exp(),t.geo['ij'],100,t.geo['valid'])
                drift=(bal(z)-bal(z+a[ii]+a[jj])).abs().max().item()
                norm_error=max(abs((route(g,t,x).norm()/g.norm()).item()-1) for x in EXTRA[4:])
                s=dict(chr=t.c,block=t.block,n=len(e),rank=t.U.shape[1],scale_error=drift,
                    gradient_error=float((ref-g).norm()/g.norm()),orthogonal_error=float((t.U.T@h).norm()/h.norm()),
                    recombination=float((g-pair-end).norm()/g.norm()),component_inner=float(abs(pair@end)/(g@g)),
                    pair_share=float(pair@pair/(g@g)),norm_error=norm_error,
                    max_structure_columns=sum(len(v['ids'])-1 for v in t.geo['scales'].values()))
                assert max(s['gradient_error'],s['orthogonal_error'])<1e-6 and max(norm_error,drift,s['recombination'],s['component_inner'])<1.e-9,s
                for angle in ['Pair','End','PairNorm','EndNorm','RandPair','RandEnd']:
                    # The test of the actual vector-Jacobian product is run outside no_grad below.
                    assert torch.isfinite(route(g,t,angle)).all()
            for arm in EXTRA[2:]:
                y=terms(net,node,t,arm,cal)
                exact=h+route(g,t,arm)
                back=torch.autograd.grad(y[0],y[4])[0].double()
                assert (back-exact).norm()/exact.norm()<1.e-6
            stats.append(s)
    return stats

@torch.no_grad()
def metric(net,train,arm,cal,step):
    # Profile, slope and pixel are recorded separately for interventions without a scalar objective.
    vals=torch.stack([torch.stack([torch.stack(terms(net,node,t,arm,cal,False)[:4]) for t in ts]).mean(0) for node,ts in train]).mean(0)
    assert torch.isfinite(vals).all()
    return dict(step=step,**dict(zip(('reference_sum','pixel','profile','slope'),vals.cpu().tolist())))
@torch.no_grad()
def replay(net,train):
    preds=[]
    for node,ts in train:
        h=net.encoder(node)
        preds.extend(net(h,t.ij,t.x,t.base,t.ok).exp() for t in ts)
    return torch.cat(preds)
def run(k,arms,seeds,device,outdir,audit_only=False):
    configure()
    outdir=outdir.resolve()
    outdir.mkdir(exist_ok=True,parents=True)
    opened=allow_one_fold(k,outdir)
    checks={f:sha(HERE/f) for f in ('fit.py','model.py','study.py')}
    cal,ctx=fold(k)
    train=[fit_set(k,c,device,cal,ctx) for c in DEV]
    checknet=model(7).to(device)
    assert sum(p.numel() for p in checknet.parameters())==54282
    ref=next(x for x in cal['reference'] if x['seed']==7)
    assert ref['initial_hash']==statehash(checknet)
    initial=metric(checknet,train,'Full',cal,0)
    assert max(abs(initial[q]-ref['trace'][0][q]) for q in ('pixel','profile','slope'))<1e-7,initial
    if audit_only or not (outdir/'preflight.json').exists():
        stats=inspect(checknet,train,cal)
        write(outdir/'preflight.json',dict(k=k,initial=initial,sources=checks,measurements=stats,access=sorted(opened)))
        print('preflight',k,len(stats),initial,flush=True)
    else:
        assert J(outdir/'preflight.json')['sources']==checks
    if audit_only:return
    for sd in seeds:
        f=verified(f'data/fold{k}/order_{sd}.npy')
        ref=next(x for x in cal['reference'] if x['seed']==sd)
        assert ref['schedule_sha256']==sha(f)
        schedule=np.load(f)
        for arm in arms:
            name=f'{arm}_s{sd}'
            record=outdir/(name+'.json')
            weights=outdir/(name+'.pt')
            if record.exists():
                r=J(record)
                assert r['sources']==checks and r['weights']==sha(weights)
                print('verified',k,name,flush=True)
                continue
            net=model(sd).to(device)
            assert statehash(net)==ref['initial_hash']
            opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
            t0=time.perf_counter();trace=[];grads=[]
            for step in range(361):
                if step%120==0:
                    net.eval()
                    trace.append(metric(net,train,arm,cal,step))
                if step==360:break
                net.train(); opt.zero_grad(set_to_none=True)
                values=[terms(net,n,ts[schedule[step,j]],arm,cal)[0] for j,(n,ts) in enumerate(train)]
                loss=torch.stack(values).mean()
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if not torch.isfinite(loss):raise ValueError((name,k,step))
                if step%30==0 or step==359:grads.append([step,float(norm)])
                if step==359:assert all(p.grad is not None for p in net.parameters())
                opt.step()
            net.eval()
            torch.save(net.state_dict(),weights)
            other=model(sd).to(device)
            other.load_state_dict(torch.load(weights,weights_only=True,map_location=device))
            other.eval()
            assert torch.equal(replay(net,train),replay(other,train))
            sec=time.perf_counter()-t0
            write(record,dict(k=k,seed=sd,arm=arm,device=str(device),elapsed_seconds=sec,steps=360,sources=checks,
                initial_hash=ref['initial_hash'],final_hash=statehash(net),weight_replay_max_error=0.,
                weights=sha(weights),order=sha(f),trace=trace,grad_norm=grads,opened=sorted(opened)))
            print('saved',k,name,round(sec,1),flush=True)
    write(outdir/'run_access.json',dict(k=k,opened=sorted(opened),sources=checks,finished=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',required=True,type=int,choices=FOLDS)
    p.add_argument('--arm',nargs='+',choices=ALL,default=list(ALL))
    p.add_argument('--seed',nargs='+',choices=SEEDS,type=int,default=SEEDS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'retrained')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    run(args.fold,args.arm,args.seed,args.device,args.out/f'fold{args.fold}',args.check)

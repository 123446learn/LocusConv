"""Check the finite remainder and the curvature of the profiled pair loss on fitting data.
Each child reads one RPE training fold. The parent compares only diagnostic tables.
"""
import os,sys,json,subprocess,argparse
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve()
BASE=HERE.parents[1]
ROOT=Path(os.environ.get('CONTACT_STUDY',BASE)).resolve()
OUT=BASE/'computed'/'curvature'
def chosen(edges,i,j):
    index={tuple(e):k for k,e in enumerate(edges)}
    pattern={(i,j):-1,(i+1,j):1,(i,j+1):1,(i+2,j+1):-1,(i+1,j+2):-1,(i+2,j+2):1}
    return np.asarray([index[e] for e in pattern]),np.asarray(list(pattern.values()))
def single(k,dest):
    import torch
    from study import configure,DEV,SEEDS,allow_one_fold,fold,fit_set,sha,J
    from readout import witness,properties
    from model import model,Balanced
    from poisson_fit import attach,profile,kl
    configure()
    folder=ROOT/'weights'/f'fold{k}'
    receipt=J(folder.parent/'WEIGHTS.json')
    opened=allow_one_fold(k,folder.resolve())
    cal,ctx=fold(k)
    data=[fit_set(k,c,'cpu',cal,ctx) for c in DEV]
    def check(net,node,t):
        edges,A,R,dist=properties(t)
        attach(t,'cpu')
        eta=net(net.encoder(node),t.ij,t.x,t.base,t.ok).double()
        rate=eta.exp()
        z=Balanced.apply(rate,t.geo['ij'],100,t.geo['valid']).numpy()
        old=witness(t,z)
        i,j=old['i'],old['j']
        ids,sgn=chosen(edges,i,j)
        h=np.zeros_like(z)
        h[ids]=old['eps']*sgn/z[ids]
        # z*(1+h) stays balanced. The same shift of the input log rates realizes that map.
        delta=np.log1p(h)
        zz=Balanced.apply(rate*torch.as_tensor(1+h),t.geo['ij'],100,t.geo['valid']).numpy()
        balerr=np.max(abs(z*(1+h)-zz))
        sperr=max(np.max(abs(np.log2(r@z)-np.log2(r@zz))) for r in R)
        # u and v match the very same observed weighted margins.
        m=t.ex*rate
        def fit(a):
            trial=m*torch.exp(torch.as_tensor(a))
            val=trial*profile(trial,t)
            assert (val>0).all()
            assert float(abs(t.A.T@val/t.totals-1).max())<1.e-10
            return val
        u=fit(np.zeros_like(z)); v=fit(delta)
        first=(u-t.r).numpy()@delta
        remainder=float(kl(t.r,v)-kl(t.r,u))-first
        exact=float(kl(u,v))
        # The same identity at a pure endpoint shift gives zero.
        shift=A@(.35*np.sin(np.arange(A.shape[1])))
        v0=fit(shift)
        control=abs(float(kl(t.r,v0)-kl(t.r,u))-(u-t.r).numpy()@shift)
        weights=u.numpy()
        def hessian(d):
            b=np.linalg.solve(A.T@(weights[:,None]*A),A.T@(weights*d))
            residual=d-A@b
            return weights*residual,weights@(residual**2)
        hv,curve=hessian(h)
        _,null=hessian(shift)
        # h is tangent to the constant-profile surface. Differentiate the envelope gradient.
        step=1.e-4
        hv_fd=((fit(step*h)-fit(-step*h))/(2*step)).numpy()
        discrepancy=np.linalg.norm(hv_fd-hv)/np.linalg.norm(hv)
        assert max(balerr,sperr)<1.e-9
        assert min(remainder,exact,curve)>0 and abs(exact-remainder)<1.e-10
        assert max(abs(hv@h-curve),null,control)<1.e-10 and discrepancy<1.e-6
        return dict(i=i,j=j,balanced_error=balerr,profile_error=sperr,loss_change_minus_linear=remainder,
                    adjusted_divergence=exact,identity_error=abs(remainder-exact),endpoint_gap_abs=control,
                    tangent_curvature=curve,endpoint_curvature=null,hvp_relative_error=discrepancy)
    rows=[]
    with torch.no_grad():
        for arm in ['Init','Off','Full']:
            for seed in [7] if arm=='Init' else SEEDS:
                net=model(seed)
                if arm!='Init':
                    path=folder/f'{arm}_s{seed}.pt'
                    assert sha(path)==receipt[f'fold{k}/{path.name}']
                    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                net.eval()
                for node,blocks in data:
                    for t in blocks:
                        rows.append(dict(fold=k,model=arm,seed=seed,chrom=t.c,block=t.block,**check(net,node,t)))
    pd.DataFrame(rows).to_csv(dest,index=False)
    print(k,len(rows),'checked',sorted(opened),flush=True)
def all_folds(dest):
    dest.mkdir(parents=True,exist_ok=True)
    archive=BASE/'summaries'
    if not archive.is_dir():archive=BASE/'work'
    rows=[]
    for k in [1,2,3]:
        subprocess.run([sys.executable,'-B','-X','utf8',str(HERE),'--fold',str(k),'--out',str(dest)],check=True)
        df=pd.read_csv(dest/f'curvature_{k}.csv',float_precision='round_trip')
        ref=pd.read_csv(archive/f'tables/readout_{k}.csv')
        keys=['fold','model','seed','chrom','block','i','j']
        pd.testing.assert_frame_equal(df[keys],ref[keys])
        rows.append(df)
    t=pd.concat(rows,ignore_index=True)
    assert len(t)==378 and len(t[['chrom','block']].drop_duplicates())==27
    t.to_csv(dest/'pair_geometry.csv',index=False)
    check=archive/'additional/pair_geometry.csv'
    if check.exists() and check.resolve()!=(dest/'pair_geometry.csv').resolve():
        pd.testing.assert_frame_equal(t,pd.read_csv(check,float_precision='round_trip'),check_exact=False,rtol=1.e-7,atol=1.e-7)
    print(t.iloc[:,7:].agg(['min','max']).T.to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,choices=(1,2,3))
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    dest=a.out.resolve()
    if not any(dest.is_relative_to((BASE/d).resolve()) for d in ['computed','work/additional']):raise ValueError(dest)
    if a.fold is None:all_folds(dest)
    else:
        with (dest/f'curvature_{a.fold}.csv').open('w',encoding='utf-8',newline='') as sink:single(a.fold,sink)

"""Measure which parts of the fitted pair gradient are visible to the two profiles.
The comparison is descriptive. All inputs are fold-specific fitting slices and locked weights.
"""
from pathlib import Path
import os,sys,subprocess,argparse
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np,pandas as pd
HERE=Path(__file__).resolve()
BASE=HERE.parents[1]
ROOT=Path(os.environ.get('CONTACT_STUDY',BASE)).resolve()
def measure(k,group,sink):
    import torch
    from scipy.linalg import helmert
    from study import configure,allow_one_fold,DEV,SEEDS,fit_set,fold,J,sha
    from readout import properties
    from model import model,Balanced
    from poisson_fit import attach,profile
    configure()
    arms={'weights':['Init','Off','Full','Poisson'],'poisson_weights':['Profiled','Margins']}[group]
    folder=ROOT/group/f'fold{k}'
    receipt=J(folder.parent/'WEIGHTS.json')
    opened=allow_one_fold(k,folder.resolve())
    cal,ctx=fold(k)
    train=[fit_set(k,c,'cpu',cal,ctx) for c in DEV]
    def check(net,node,t):
        rate=net(net.encoder(node),t.ij,t.x,t.base,t.ok).double().exp()
        z=Balanced.apply(rate,t.geo['ij'],100,t.geo['valid']).numpy()
        _,A,R,_=properties(t)
        attach(t,'cpu')
        m=t.ex*rate;u=m*profile(m,t)
        assert float(abs(t.A.T@u/t.totals-1).max())<1.e-10
        g=(u-t.r).numpy()
        K=A*z[:,None]
        coef=np.linalg.solve(A.T@K,K.T)
        # Derivative of the centered log profiles in orthonormal contrasts.
        def visible(r):
            raw=(r*z-(r@K)@coef)/((r@z)[:,None]*np.log(2))
            return helmert(len(r))@raw
        G=np.vstack([visible(r) for r in R])
        # Cross-check the normal equations against a reduced QR projection.
        p=t.U.numpy()
        ge=p@(p.T@g)
        Q,tri=np.linalg.qr(G.T,mode='reduced')
        gw=Q@(Q.T@g)
        gw2=G.T@np.linalg.solve(G@G.T,G@g)
        gr=g-ge-gw
        norm=np.linalg.norm(g)
        sq=lambda v:float((v@v)/(norm*norm))
        s1,s2,s3=sq(ge),sq(gw),sq(gr)
        null=float(np.linalg.norm(G@gr)/np.linalg.norm(gr)/np.linalg.norm(G))
        disagreement=float(np.linalg.norm(gw2-gw)/norm)
        err=abs(s1+s2+s3-1)
        minimum=float(abs(tri.diagonal()).min())
        assert max(s1,null,disagreement,err)<1.e-9 and minimum>1.e-9
        return dict(pairs=len(z),profile_rank=len(G),endpoint_dimension=A.shape[1],gradient_norm=norm,
          endpoint_share=s1,profile_share=s2,residual_share=s3,residual_norm=np.linalg.norm(gr),
          relative_null_error=null,projection_disagreement=disagreement,energy_error=err,min_pivot=minimum)
    rows=[]
    with torch.no_grad():
        for arm in arms:
            for seed in [7] if arm=='Init' else SEEDS:
                net=model(seed)
                if arm!='Init':
                    path=folder/f'{arm}_s{seed}.pt'
                    assert sha(path)==receipt[f'fold{k}/{path.name}']
                    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                net.eval()
                for node,blocks in train:
                    for t in blocks:
                        rows.append(dict(fold=k,model=arm,seed=seed,chrom=t.c,block=t.block,**check(net,node,t)))
    pd.DataFrame(rows).to_csv(sink,index=False)
    print(k,group,len(rows),sorted(opened),flush=True)
def run(dest):
    dest.mkdir(parents=True,exist_ok=True)
    results=[]
    for k in [1,2,3]:
        for group in ['weights','poisson_weights']:
            subprocess.run([sys.executable,'-B','-X','utf8',str(HERE),'--fold',str(k),'--group',group],check=True)
            results.append(pd.read_csv(dest/f'{group}_{k}.csv',float_precision='round_trip'))
    t=pd.concat(results,ignore_index=True)
    assert not t.duplicated(['fold','model','seed','chrom','block']).any()
    assert len(t)==864 and len(t[['chrom','block']].drop_duplicates())==27
    assert sorted(t.groupby('model').size())==[54,162,162,162,162,162]
    t.to_csv(dest/'pair_signal.csv',index=False)
    summary=t.groupby('model',sort=False).agg(
        appearances=('block','size'),mean_profile=('profile_share','mean'),
        mean_residual=('residual_share','mean'),minimum=('residual_share','min'),maximum=('residual_share','max'),
        mean_norm=('gradient_norm','mean'),mean_residual_norm=('residual_norm','mean')).reset_index()
    summary.to_csv(dest/'signal_summary.csv',index=False)
    archive=BASE/'summaries/additional/pair_signal.csv'
    if archive.exists():pd.testing.assert_frame_equal(t,pd.read_csv(archive,float_precision='round_trip'),rtol=1.e-7,atol=1.e-8)
    print(summary.to_string(index=False))
    print(t[['relative_null_error','projection_disagreement','energy_error','endpoint_share']].max().to_string())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,choices=(1,2,3))
    parser.add_argument('--group',choices=['weights','poisson_weights'])
    a=parser.parse_args()
    dest=BASE/'computed/pair_signal'
    if a.fold is None:run(dest)
    else:
        with (dest/f'{a.group}_{a.fold}.csv').open('w',encoding='utf-8',newline='') as sink:measure(a.fold,a.group,sink)

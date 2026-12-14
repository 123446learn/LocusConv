"""A constructive finite ambiguity and local differential diagnostics on fitting blocks only."""
import argparse
from pathlib import Path
import numpy as np,torch,pandas as pd
from study import DEV,SEEDS,ROOT,configure,allow_one_fold,fold,fit_set,sha,J
from model import model, Balanced,LOSSES
from fit import terms
def properties(t):
    edges=t.geo['ij'].cpu().numpy()
    a=np.zeros((len(edges),100))
    a[np.arange(len(edges))[:,None],edges]=1.
    a=a[:,a.any(axis=0)]
    assert a.shape[1]==t.U.shape[1]
    R=[s['R'].cpu().numpy() for s in t.geo['scales'].values()]
    d=np.diff(edges,axis=1).ravel()
    return edges,a,R,d
def witness(t,b):
    edges,a,R,d=properties(t)
    index={tuple(e):k for k,e in enumerate(edges)}
    # Difference between two adjacent 2 x 2 checkerboards. Four positive endpoints per square.
    ids=None
    for i in sorted(range(90),key=lambda k:abs(k-30)):
        j=i+5
        signed={(i,j):-1,(i+1,j):1,(i,j+1):1,(i+2,j+1):-1,(i+1,j+2):-1,(i+2,j+2):1}
        if signed.keys()<=index.keys():
            ids=[index[key] for key in signed]
            break
    assert ids is not None
    v=np.zeros(len(edges));v[ids]=list(signed.values())
    eps=.4*b[ids].min()
    assert eps>0
    alt=b+eps*v;assert (alt>0).all()
    assert np.all(a.T@v==0) and np.all(np.bincount(d,weights=v)==0)
    rerr=max(abs(r@v).max() for r in R)
    err=max(abs(np.log2(r@alt)-np.log2(r@b)).max() for r in R)
    assert max(rerr,err)<1.e-10
    return dict(i=i,j=j,eps=eps,six_exact=rerr,profile_error=err,rows=abs(a.T@alt-1).max(),
        distance=abs(np.bincount(d,weights=b)-np.bincount(d,weights=alt)).max(),min_alt=alt.min())
def diagnostic(net,node,t,cal):
    y=terms(net,node,t,'Full',cal)
    eta=y[4]
    g=torch.autograd.grad(y[-1],eta,retain_graph=True)[0].double().cpu().numpy()
    h=torch.autograd.grad(y[-2],eta)[0].double().cpu().numpy()
    b=Balanced.apply(eta.detach().exp().double(),t.geo['ij'],100,t.geo['valid']).cpu().numpy()
    edges,a,R,d=properties(t)
    P=t.U.cpu().numpy()
    W=a*b[:,None]
    H=a.T@W
    def jac(r):
        raw=(r*b[None,:]-(r@W)@np.linalg.solve(H,W.T))/((r@b)[:,None]*np.log(2))
        return raw-raw.mean(0,keepdims=True)
    G=np.vstack([jac(r) for r in R])
    u,s,v=np.linalg.svd(G,full_matrices=False)
    r=(s>s[0]*1e-9).sum()
    v=v[:r,:]
    null_res=abs(G@a).max()
    gend=P@(P.T@g)
    gwindow=v.T@(v@g)
    other=g-gend-gwindow
    h_err=np.linalg.norm(v.T@(v@h)-h)/np.linalg.norm(h)
    rel=lambda z:float((z@z)/(g@g))
    ratio=rel(gend)+rel(gwindow)+rel(other)
    assert max(abs(ratio-1),h_err,null_res)<2.e-6,(ratio,h_err,null_res)
    return dict(n=len(b),end_rank=a.shape[1],profile_max=sum(len(z)-1 for z in R),profile_rank=r,
        hidden_rank=len(b)-r-a.shape[1],hidden_df=(len(b)-r-a.shape[1])/len(b),
        endpoint=rel(gend),profile=rel(gwindow),hidden=rel(other),norm_g=np.linalg.norm(g),
        cosine_g_h=float(g@h/(np.linalg.norm(g)*np.linalg.norm(h))),
        orth_err=null_res,span_error=h_err,**witness(t,b))
def run(k,sink):
    configure()
    base=ROOT/'weights'/f'fold{k}'
    receipt=J(base.parent/'WEIGHTS.json')
    opened=allow_one_fold(k,base.resolve())
    cfg,ctx=fold(k)
    train=[fit_set(k,c,'cpu',cfg,ctx) for c in DEV]
    rows=[]
    for method in ['Init','Off','Full']:
        for sd in ([7] if method=='Init' else SEEDS):
            m=model(sd)
            if method!='Init':
                path=base/f'{method}_s{sd}.pt'
                assert sha(path)==receipt['fold%d/%s'%(k,path.name)]
                m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            m.eval()
            for node,blocks in train:
                for block in blocks:
                    rows.append(dict(fold=k,model=method,seed=sd,chrom=block.c,block=block.block,**diagnostic(m,node,block,cfg)))
    df=pd.DataFrame(rows);df.to_csv(sink,index=False)
    print(df.groupby('model')[['endpoint','profile','hidden','profile_rank','hidden_df','span_error']].mean().to_string(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',required=True,type=int,choices=(1,2,3))
    p.add_argument('--out',type=Path,default=ROOT/'computed'/'gradient_checks')
    a=p.parse_args()
    # Open a single write-only output. The fold reader still has no access to other folds or evaluation labels.
    a.out=a.out.resolve()
    if not a.out.is_relative_to((ROOT/'computed').resolve()):raise ValueError('Choose a folder under computed/.')
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/f'readout_{a.fold}.csv').open('w',encoding='utf-8',newline='') as sink:run(a.fold,sink)

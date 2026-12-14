"""Portable file layout and deterministic, fold-specific input readers."""
import hashlib,json,os,sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np, torch
from model import geometry,profiles
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('CONTACT_STUDY',HERE.parent)).resolve()
DEV=['chr4','chr11']
COHORTS={'RPE':['chr1','chr22','chr21','chr17','chr12','chr15'],'H9':['chr3','chr5','chr7','chr9','chr21']}
SEEDS=(7,17,29)
FOLDS=(1,2,3)
EXTRA=('MSE','Poisson','Pair','End','PairNorm','EndNorm','RandPair','RandEnd')
ALL=('Full','Off')+EXTRA
def configure():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()
def statehash(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def J(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def verified(rel):
    p=ROOT/rel
    if sha(p)!=J(ROOT/'INPUTS.json')[rel]:raise ValueError(rel)
    return p
def read_arrays(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def normal(study,c):
    assert c in COHORTS.get(study,[]) or (study=='RPE' and c in DEV)
    z=read_arrays(verified(f'data/inputs/{study}_{c}.npz'))
    z['pp']=z['pp'].astype(np.int64)
    assert set(z)=={'pp','valid','N','x','av','node'} and z['valid'][z['pp']].all()
    return z
def fold(k):
    assert k in FOLDS
    cfg=J(verified(f'data/fold{k}/calibration.json'))
    ctx=read_arrays(verified(f'data/fold{k}/context.npz'))
    return cfg,ctx
def normalized(x,ctx):
    return np.clip((x-ctx['mean'][:286])/ctx['sd'][:286],-8,8).astype('f')
def fit_set(k,c,device,cal,ctx):
    """Read only the two treatment slices permitted in this fit."""
    assert c in DEV and k in FOLDS
    a=normal('RPE',c)
    r=read_arrays(verified(f'data/fold{k}/{c}_fit.npz'))
    assert np.array_equal(r['blocks'],cal['fit_blocks'][c])
    assert not set(r['blocks']).intersection(cal['hold_blocks'][c])
    assert np.allclose(r['counts'].T/r['exposure'][:,None],r['library_cpm'])
    X=normalized(a['x'],ctx);X[~a['av'],266:]=0
    ten=lambda x:torch.as_tensor(x,device=device)
    blocks=[]
    for b in r['blocks']:
        b=int(b)
        u=a['pp'][:,0]//100==b;v=r['pairs'][:,0]//100==b
        edges=a['pp'][u];dist=np.diff(edges,axis=1).ravel()
        assert np.array_equal(edges,r['pairs'][v])
        g=geometry(edges-100*b,a['valid'][100*b:100*b+100],device)
        bands=np.searchsorted([6,12,18,38],dist)
        t=SimpleNamespace(c=c,block=b,ij=ten(edges),geo=g,x=ten(X[u]),ok=ten(a['av'][u]),
            base=ten(ctx['log_cpm'][dist].astype('f')),y=ten(r['mean_cpm'][v]),counts=ten(r['counts'][v]),
            exposure=ten(r['exposure']),alpha=ten(np.asarray(cal['alpha'])[bands]),
            wt=ten((1/(4*np.bincount(bands)[bands])).astype('f')).double())
        t.target=profiles(t.y,g)
        # The two matrices are orthonormal bases for the endpoint span and a rank-matched control.
        A=np.zeros((len(edges),100))
        A[np.arange(len(A))[:,None],edges-100*b]=1
        A=A[:,np.any(A,axis=0)]
        U,T=np.linalg.qr(A,mode='reduced')
        if abs(T.diagonal()).min()<1e-9:
            U,s,_=np.linalg.svd(A,full_matrices=False)
            U=U[:,s>1e-9]
        assert abs(U.T@U-np.eye(U.shape[1])).max()<1e-9
        assert abs(U@(U.T@A)-A).max()<1e-9
        gen=np.random.default_rng(261213+int(c[3:])*1000+b)
        perm=np.arange(len(A))
        for d in np.unique(dist):
            where=np.flatnonzero(dist==d);perm[where]=gen.permutation(where)
        assert np.array_equal(dist[perm],dist)
        t.U=ten(U.copy(order='C'));t.random=ten(U[perm].copy(order='C'))
        blocks.append(t)
    return ten(a['node']),blocks
def allow_one_fold(k,outdir):
    """Reject attempts to read evaluation or other-fold arrays from a training process."""
    root=ROOT.resolve()
    paths={root/f'data/inputs/RPE_{c}.npz' for c in DEV}
    files={'context.npz','chr4_fit.npz','chr11_fit.npz','calibration.json'}|{f'order_{s}.npy' for s in SEEDS}
    paths|={root/f'data/fold{k}/{name}' for name in files}
    paths.add(root/'INPUTS.json')
    opened=set()
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,os.PathLike,bytes)):return
        p=Path(os.fsdecode(args[0]))
        if p.name=='target.npy' or '5858334' in p.name:raise PermissionError(p)
        if p.suffix.lower() not in ('.npy','.npz','.pt','.csv','.gz','.pkl','.hic','.mcool','.cool','.json'):return
        if p.is_relative_to(root):
            if p in paths:opened.add(p.relative_to(root).as_posix())
            elif not p.is_relative_to(outdir):raise PermissionError(p)
    sys.addaudithook(hook)
    return opened

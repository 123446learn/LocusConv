"""Normal-input inference for the example pair + bin-share model.

The PyTorch path calls the unmodified Source class. The NumPy path uses an
independent float64 implementation of the same operations. Both read arrays
with allow_pickle=False. No labels or references are read during prediction.
"""
from pathlib import Path
import argparse, json, math, sys
import numpy as np
HERE=Path(__file__).resolve().parent
SEEDS=(7,17,29)
FOLDS=(1,2,3)
RTOL=2e-5
ATOL=2e-7

def load_arrays(path):
    with np.load(path,allow_pickle=False) as fp:
        return {k:fp[k] for k in fp.files}

def validate(z):
    if set(z)!=set(('node','pp','av','x')):
        raise ValueError('Expected node, pp, av, x.')
    pp,x,av,node=z['pp'],z['x'],z['av'],z['node']
    n=len(pp)
    if n<1 or pp.shape!=(n,2) or pp.dtype.kind not in 'iu' or x.shape!=(n,286) or av.shape!=(n,) or av.dtype.kind!='b':
        raise ValueError('Invalid input dimensions or pair/availability type.')
    if node.ndim!=2 or node.shape[1]!=80 or not np.isfinite(node).all() or not np.isfinite(x).all():
        raise ValueError('Invalid normal features.')
    pp=pp.astype(np.int64)
    d=pp[:,1]-pp[:,0]
    if pp.min()<0 or pp.max()>=len(node) or d.min()<2 or d.max()>38 or np.any(pp[:,0]//100!=pp[:,1]//100):
        raise ValueError('Expected within-block pairs at offsets 2 through 38.')
    return pp,d

def gelu(x):
    # Exact normal CDF, using only the Python standard library and NumPy.
    u=(x/math.sqrt(2.)).ravel()
    return .5*x*(1.+np.fromiter(map(math.erf,u),dtype=np.float64,count=u.size).reshape(x.shape))

def numpy_forward(w,node,pp,x,bg,av):
    w={k:v.astype('d') for k,v in w.items()}
    def layer(h,prefix):
        return h@w[prefix+'.weight'].T+w[prefix+'.bias']
    def norm(h,prefix):
        q=h-h.mean(1,keepdims=True)
        return q/np.sqrt((q*q).mean(1,keepdims=True)+1e-5)*w[prefix+'.weight']+w[prefix+'.bias']
    h=gelu(layer(node.astype('d'),'encoder.input'))
    padded=np.pad(h,((2,2),(0,0)))
    v=w['encoder.local.bias'].copy()
    for i in range(5):
        v=v+padded[i:i+len(h)]@w['encoder.local.weight'][:,:,i].T
    h+=gelu(v)
    for i in range(2):
        p=f'encoder.layers.{i}'
        h+=layer(gelu(layer(norm(h,p+'.norm'),p+'.ff.0')),p+'.ff.2')
    h=norm(h,'encoder.norm')
    a,b=h[pp[:,0]],h[pp[:,1]]
    pair=np.hstack([a+b,abs(a-b),a*b])
    c=np.hstack([pair,x[:,:266]])
    core=layer(gelu(layer(gelu(layer(c,'decoder.0')),'decoder.2')),'decoder.4')[:,0]
    side=np.hstack([pair,np.where(av[:,None],x[:,266:],0.)])
    delta=layer(gelu(layer(side,'profile_head.0')),'profile_head.2')[:,0]
    return np.exp(bg+np.clip(core+np.where(av,np.clip(delta,-3,3),0.),-12,12))

def torch_forward(w,node,pp,x,bg,av,device):
    import torch
    from legacy.model import Source
    torch.set_num_threads(1)
    if device=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable. Use --backend torch for CPU.')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    net=Source()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in w.items()},strict=True)
    net=net.to(device).eval()
    def t(a):return torch.as_tensor(a,device=device)
    with torch.inference_mode():
        h=net.encoder(t(node.astype('f',copy=False)))
        return net(h,t(pp),t(x),t(bg),t(av)).exp().cpu().numpy()

def predict(input_file,backend,folder=HERE/'demo'):
    if backend not in ('numpy','torch','cuda'):raise ValueError(backend)
    z=load_arrays(input_file)
    pp,d=validate(z)
    weights=load_arrays(folder/'parameters.npz')
    scale=load_arrays(folder/'normalization.npz')
    out={}
    for s in SEEDS:
        predictions=[]
        for k in FOLDS:
            pre=f'f{k}_s{s}__'
            w={n[len(pre):]:v for n,v in weights.items() if n.startswith(pre)}
            x=np.clip((z['x']-scale[f'f{k}_mean'])/scale[f'f{k}_sd'],-8,8).astype('f')
            bg=scale[f'f{k}_log_cpm'][d].astype('f')
            args=(w,z['node'],pp,x,bg,z['av'])
            y=numpy_forward(*args) if backend=='numpy' else torch_forward(*args,'cuda' if backend=='cuda' else 'cpu')
            if y.shape!=(len(pp),) or not np.isfinite(y).all() or y.min()<=0:
                raise ValueError('Invalid contact rates.')
            predictions.append(y)
        out[f's{s}']=np.mean(np.stack(predictions),axis=0,dtype=np.float64)
    out['mean3']=np.mean(np.stack(list(out.values())),axis=0,dtype=np.float64)
    return pp,out

def compare(actual,expected):
    keys={'s7','s17','s29','mean3'}
    if set(actual)!=keys or set(expected)!=keys:raise ValueError('Missing or unexpected score keys.')
    stats={}
    for key in sorted(keys):
        y,ref=actual[key],expected[key]
        if ref.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(ref).all() or ref.min()<=0 or y.min()<=0:
            raise ValueError(f'Invalid shapes or rates in {key}')
        err=abs(y-ref)
        bad=err>(ATOL+RTOL*abs(ref))
        stats[key]={'pairs':int(len(ref)),'max_abs':float(err.max()),'max_rel':float((err/abs(ref)).max()),
                    'mean_abs':float(err.mean()),'outside_tolerance':int(bad.sum()),'bitwise_equal':bool(np.array_equal(y,ref))}
        if bad.any():raise AssertionError(f'{key} exceeded numeric tolerance: {stats[key]}')
    return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--backend',choices=['numpy','torch','cuda'],default='torch')
    args=ap.parse_args()
    if args.output.exists() or args.output.suffix!='.npz':
        raise SystemExit('Use a new .npz output path.')
    pp,pred=predict(args.input,args.backend)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('xb') as fp:np.savez_compressed(fp,pp=pp,**pred)
    print(json.dumps({'backend':args.backend,'pairs':len(pp),'mean_rate':float(pred['mean3'].mean())}))

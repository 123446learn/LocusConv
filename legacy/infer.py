"""Apply frozen folds using normal-only inputs. One response map per seed."""
import argparse,time
from pathlib import Path
import numpy as np, torch
from model import model
from study import SEEDS,FOLDS,ROOT,EXTRA,HERE,COHORTS,configure,normal,verified,sha,write,J,normalized,read_arrays

NAMES=('Full','Off')+EXTRA+('RepeatFull','RepeatOff')
def read_models(weights,directory,names,device):
    models={};checks={}
    for k in FOLDS:
        for sd in SEEDS:
            for a in names:
                key=f'fold{k}/{a}_s{sd}.pt'
                file=directory/key
                if weights:assert sha(file)==weights[key],key
                net=model(sd).to(device)
                net.load_state_dict(torch.load(file,map_location=device,weights_only=True))
                net.eval();models[a,sd,k]=net;checks[key]=sha(file)
    return models,checks
@torch.inference_mode()
def apply(z,mats,params,device):
    pairs=z['pp'];ds=np.diff(pairs,axis=1).ravel()
    ix=[torch.as_tensor(np.flatnonzero(pairs[:,0]//100==v),device=device) for v in np.unique(pairs[:,0]//100)]
    node=torch.as_tensor(z['node'],device=device)
    pp=torch.as_tensor(pairs,device=device);av=torch.as_tensor(z['av'],device=device)
    out={};n=len(pp)
    for k in FOLDS:
        features=torch.as_tensor(normalized(z['x'],params[k]),device=device)
        background=torch.as_tensor(params[k]['log_cpm'][ds].astype('f'),device=device)
        for (name,seed,fold_id),net in mats.items():
            if fold_id!=k:continue
            h=net.encoder(node);rate=torch.full((n,),torch.nan,device=device)
            for ids in ix:
                rate[ids]=net(h,pp[ids],features[ids],background[ids],av[ids]).exp()
            assert torch.isfinite(rate).all() and rate.min()>0
            out.setdefault(f'{name}_s{seed}',[]).append(rate.cpu().numpy())
    assert all(len(v)==3 for v in out.values())
    return {name:np.mean(np.stack(v),axis=0,dtype='d') for name,v in out.items()}
def predict(studies,chrom,names,weights_dir,dest,device):
    configure()
    wgt=weights_dir/'WEIGHTS.json'
    weights=J(wgt) if wgt.exists() else {}
    mats,hashes=read_models(weights,weights_dir,names,device)
    params={k:read_arrays(verified(f'data/fold{k}/context.npz')) for k in FOLDS}
    dest.mkdir(parents=True,exist_ok=True)
    inputs={};out={}
    assert not (dest/'LOCK.json').exists(),'Choose another directory for the new run.'
    for study in studies:
        for c in COHORTS[study]:
            if chrom and chrom!=c:continue
            z=normal(study,c)
            name=f'{study}_{c}.npz'
            x=apply(z,mats,params,device)
            p=dest/name
            np.savez(p,pp=z['pp'].astype('i'),**x)
            inputs[name]=J(ROOT/'INPUTS.json')['data/inputs/'+name]
            out[name]=sha(p)
            print('predicted',name,len(z['pp']),len(x),flush=True)
            del x,z
    if not out:raise ValueError('Select a chromosome included in the specified study.')
    lock={'time':time.time(),'device':device,'studies':studies,'models':names,'predictions':out,'inputs':inputs,
          'weights':hashes,'code':{f:sha(HERE/f) for f in ('model.py','study.py','infer.py')}}
    write(dest/'LOCK.json',lock)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',nargs='+',choices=COHORTS,default=list(COHORTS))
    p.add_argument('--chrom')
    p.add_argument('--arm',nargs='+',choices=NAMES,default=list(NAMES))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'predictions')
    p.add_argument('--weights',type=Path,default=ROOT/'weights')
    a=p.parse_args()
    predict(a.study,a.chrom,a.arm,a.weights,a.out,a.device)

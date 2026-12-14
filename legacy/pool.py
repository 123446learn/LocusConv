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
    return {name:np.stack(v).astype('d') for name,v in out.items()}

POOL=['Off','Full','MSE','Poisson','Profiled','Margins']
def unit(pp,folds):
    """Scale each positive map to unit margins per retained bin, before averaging."""
    out=np.zeros_like(folds);max_error=0
    for block in np.unique(pp[:,0]//100):
        ix=np.flatnonzero(pp[:,0]//100==block)
        pos,ij=np.unique(pp[ix],return_inverse=True)
        i,j=ij.reshape(-1,2).T
        size=len(pos)
        mats=np.zeros((len(folds),size,size))
        mats[:,i,j]=mats[:,j,i]=folds[:,ix]
        scale=np.sqrt(1/mats.sum(-1))
        for t in range(200):
            rows=scale*(mats@scale[...,None])[...,0]
            if t%12==0 and np.max(np.abs(rows-1))<1.e-12:break
            scale/=np.sqrt(rows)
        for t in range(20):
            v=mats*scale[:,None,:]*scale[:,:,None];rows=v.sum(-1)
            err=np.max(np.abs(rows-1))
            if err<1.e-12:break
            h=v.copy();ind=np.arange(size);h[:,ind,ind]+=rows
            delta=np.linalg.solve(h,(rows-1)[...,None])[...,0]
            scale*=np.exp(-delta.clip(-1,1))
        max_error=max(max_error,float(err));assert err<1.e-9
        out[:,ix]=v[:,i,j]
    assert out.min()>0
    return out,max_error
def run(dest,device='cuda'):
    configure()
    mats={};wgt={}
    for prefix,names in [('',POOL[:4]),('poisson_',POOL[4:])]:
        d=ROOT/(prefix+'weights')
        md,hashes=read_models(J(d/'WEIGHTS.json'),d,names,device)
        mats.update(md);wgt.update(hashes)
    params={k:read_arrays(verified(f'data/fold{k}/context.npz')) for k in FOLDS}
    inputs={};receipt={};delta_max=0;unit_max=0
    labels=['Geo'+k for k in POOL]+['Pre'+k for k in POOL]
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'LOCK.json').exists()
    for study,cs in COHORTS.items():
        for c in cs:
            z=normal(study,c);pp=z['pp'];name=f'{study}_{c}.npz'
            fold_values=apply(z,mats,params,device)
            x={}
            for prefix,methods in [('',POOL[:4]),('poisson_',POOL[4:])]:
                d=ROOT/(prefix+'predictions')
                assert sha(d/name)==J(d/'LOCK.json')['predictions'][name]
                with np.load(d/name) as old:
                    assert np.array_equal(old['pp'],pp)
                    for a in methods:
                        for sd in SEEDS:
                            k=f'{a}_s{sd}';arr=fold_values[k]
                            gap=abs(arr.mean(0)-old[k]).max()
                            assert gap<2.e-6,(k,gap)
                            delta_max=max(float(gap),delta_max)
                            x['Geo'+k]=np.exp(np.log(arr).mean(0))
                            v,res=unit(pp,arr)
                            x['Pre'+k]=v.mean(0);unit_max=max(unit_max,res)
            p=dest/name;np.savez(p,pp=pp.astype('i'),**x)
            inputs[name]=J(ROOT/'INPUTS.json')['data/inputs/'+name];receipt[name]=sha(p)
            print(name,'max drift',delta_max,'margin error',unit_max,flush=True)
    write(dest/'LOCK.json',dict(time=time.time(),device=device,studies=list(COHORTS),models=labels,predictions=receipt,
        inputs=inputs,weights=wgt,code={f:sha(HERE/f) for f in ['study.py','model.py','pool.py']},
        original_max_error=delta_max,max_margin_error=unit_max,unit='Pre outputs have unit row sums, not raw CPM.'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'pool_predictions')
    a=p.parse_args();run(a.out,a.device)

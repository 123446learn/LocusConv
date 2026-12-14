"""Re-evaluate predictions from aligned native-pair arrays. No fitting or model selection."""
from pathlib import Path
import argparse,sys,time
import numpy as np,pandas as pd
from metrics import ice,diamond,calls,profile,profiles,blockprofiles,budget_candidates,ssim_prepare,edges,stats,structural
from study import ROOT,SEEDS,COHORTS,J,write,sha,configure,read_arrays
from linear import average,raw_predict

def curves(study,pp,valid,blocks,x):
    if study=='RPE':return profiles(len(valid),pp,x,valid)
    ret,bad=blockprofiles(pp,valid,blocks,x)
    assert not bad,bad
    return ret
def balance(study,pp,valid,blocks,v):
    if study=='RPE':
        return ice(len(valid),pp,v,valid)[0]
    out=np.full(len(pp),np.nan)
    for b in blocks:
        i=pp[:,0]//100==b
        out[i]=ice(100,pp[i]-100*b,v[i],valid[100*b:100*b+100])[0]
    return out
def local_error(pp,blocks,pred,target,pb,tb):
    arr=[]
    indices=pp[:,0]//100
    for block in blocks:
        sel=indices==block
        valid=sel&np.isfinite(pb)&np.isfinite(tb)
        n=valid.sum()
        row=dict(block=block,pairs=sel.sum(),balanced_pairs=n,raw_cpm_rmse=np.sqrt(np.mean((target[sel]-pred[sel])**2)),
             log1p_cpm_rmse=np.sqrt(np.mean((np.log1p(pred[sel])-np.log1p(target[sel]))**2)),
             balanced_rmse=np.sqrt(np.mean((pb[valid]-tb[valid])**2)))
        arr.append(row)
    return arr
def compute(study,c,lock,pred_dir,sel,extras):
    name=f'{study}_{c}.npz'
    pred=pred_dir/name
    assert sha(pred)==lock['predictions'][name]
    norm=ROOT/'normal'; ref=ROOT/'evaluation'
    assert sha(ref/name)==J(ref/'RECORD.json')['files'][name]
    assert sha(norm/name)==J(norm/'NORMAL.json')['data'][name]
    assert sha(norm/'coeff.npz')==J(norm/'NORMAL.json')['data']['coeff.npz']
    z=read_arrays(norm/name)
    y=read_arrays(ref/name)
    with np.load(ROOT/'data/inputs'/name) as q:
        valid=q['valid']
        assert np.array_equal(z['N'],q['N']) and np.array_equal(z['pp'],q['pp'])
    x=read_arrays(pred);pp=x.pop('pp').astype(np.int64)
    assert np.array_equal(pp,z['pp']) and np.array_equal(pp,y['pp'])
    blocks=np.unique(pp[:,0]//100);n=len(valid)
    d=pp[:,1]-pp[:,0];target=y['Y'];N=z['N']
    maps={}
    for a in lock['models']:
        if sel and a not in sel:continue
        for sd in SEEDS:
            maps[a,f's{sd}']=x[f'{a}_s{sd}']
    if extras:
        params=read_arrays(norm/'coeff.npz') if study=='RPE' else z
        for sd in SEEDS:maps['Linear',f's{sd}']=raw_predict(z,params[f's{sd}'])
    for m in sorted({a for a,s in maps}):
        maps[m,'mean3']=np.mean([maps[m,f's{sd}'] for sd in SEEDS],axis=0)
    if extras:
        maps['Normal','fixed']=N
        maps['Template','fixed']=.5*(N+average(N,d)[d])
    assert len(maps)>0
    Y=curves(study,pp,valid,blocks,target)
    T=balance(study,pp,valid,blocks,target)
    nc=curves(study,pp,valid,blocks,N)
    ss=ssim_prepare(n,pp,np.log1p(target));l,r=edges(pp,n)
    byd={k:np.flatnonzero(d==k) for k in range(2,39)}
    raw={};scores=[];dist=[];calls_list=[];events=[];losses=[];details=[]
    stack={'pp':pp.astype('i'),'N':N,'Y':target}
    for w in [10,20]:
        raw[w]=valid&np.isfinite(Y[w])&np.isfinite(nc[w])
        assert (valid&np.isfinite(nc[w])).sum()==raw[w].sum()
        stack[f'valid_{w}']=raw[w]
        stack[f'Y_{w}']=Y[w];stack[f'N_{w}']=nc[w]
    for (method,seed),v in maps.items():
        meta=dict(study=study,chrom=c,model=method,seed=seed)
        p=curves(study,pp,valid,blocks,v)
        pb=balance(study,pp,valid,blocks,v)
        losses.extend([{**meta,**r} for r in local_error(pp,blocks,v,target,pb,T)])
        stat=stats(target,v,N,pp,ss,byd,l,r,meta,dist)
        if seed in ('mean3','fixed'):stack[method]=v
        for w,ok in raw.items():
            check=25*w
            assert np.isfinite(p[w][ok]).all()
            if seed in ('mean3','fixed'):stack[f'{method}_{w}']=p[w]
            a=dict(**meta,kb=check)
            b=calls(p[w],ok);truth=calls(Y[w],ok);normal=calls(nc[w],ok)
            fixed=set(budget_candidates(p[w],ok,len(normal)))
            m=structural(p[w],Y[w],nc[w],ok)
            assert np.isclose(m['fixed_budget_boundary_recall'],len(fixed&truth)/len(truth))
            scores.append(dict(**a,n_pairs=len(pp),blocks=len(blocks),**m,**stat,budget_tp=len(fixed&truth),
                         budget_precision=len(fixed&truth)/len(fixed),budget_f1=2*len(fixed&truth)/(len(fixed)+len(truth))))
            for pos in sorted(truth|b|fixed|normal):
                events.append(dict(**a,bin25=pos,truth=int(pos in truth),default=int(pos in b),fixed=int(pos in fixed),normal=int(pos in normal)))
            for t in blocks:
                region=set(range(t*100,t*100+100));g=truth&region
                calls_list.append(dict(**a,block=t,centers=ok[t*100:t*100+100].sum(),truth=len(g),tp=len(g&b),
                                       calls=len(region&b),budget_tp=len(g&fixed),budget_calls=len(region&fixed)))
    return (scores,dist,calls_list,events,losses),stack
def run(pred_dir,out,select=None,extras=True):
    configure()
    lock=J(pred_dir/'LOCK.json')
    out.mkdir(parents=True,exist_ok=True)
    paths=[]
    names=['metrics','distances','blocks','events','errors']
    for study in lock['studies']:
        for c in COHORTS[study]:
            name=f'{study}_{c}'
            if name+'.npz' not in lock['predictions']:continue
            parts,cache=compute(study,c,lock,pred_dir,select,extras)
            f=out/name;f.mkdir(exist_ok=True)
            np.savez(f/'average_maps.npz',**cache)
            for col,values in zip(names,parts):
                pd.DataFrame(values).to_csv(f/(col+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':2,'mtime':0})
            paths.append(f)
            print('evaluated',name,len(parts[0]),flush=True)
    receipt={}
    for k in names:
        data=pd.concat([pd.read_csv(f/(k+'.csv.gz')) for f in paths],ignore_index=True)
        p=out/(k+('.csv.gz' if k=='events' else '.csv'))
        data.to_csv(p,index=False,compression={'method':'gzip','compresslevel':4,'mtime':0} if k=='events' else None)
        receipt[p.name]=dict(sha256=sha(p),rows=len(data))
    write(out/'RESULTS.json',dict(created=time.time(),prediction_lock=sha(pred_dir/'LOCK.json'),tables=receipt))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pred',type=Path,default=ROOT/'predictions')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--arm',nargs='+',default=None)
    p.add_argument('--no-baselines',action='store_true')
    a=p.parse_args()
    run(a.pred,a.out,a.arm,not a.no_baselines)

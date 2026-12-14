"""Post hoc normal-anchor decisions against four existing libraries at full and matched depth."""
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from study import ROOT,J,sha,COHORTS,read_arrays,verified
from libraries import COLS,SEED,DRAWS,sample
from local_checks import MODELS,CONTRASTS,winners
from metrics import profiles,calls

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(source/'anchors.csv.gz')
    d=d.query("study=='RPE' and seed!='mean3'")
    paired=[];overall=[];full=[];ref_sites=[]
    for c in COHORTS['RPE']:
        name='RPE_'+c+'.npz'
        f=ROOT/'evaluation'/name
        assert sha(f)==J(f.parent/'RECORD.json')['files'][name]
        data=read_arrays(f)
        with np.load(verified('data/inputs/'+name)) as z:
            pp=z['pp'];valid=z['valid'];n=z['N']
        assert np.array_equal(data['pp'],pp)
        N=profiles(len(valid),pp,n,valid)
        limit=min(int(data[u].sum()) for u in COLS)
        setup={}
        for w in (10,20):
            x=d[(d.chrom==c)&(d.kb==25*w)]
            loc=np.array(sorted(calls(N[w],valid&np.isfinite(N[w]))))
            idx=loc[:,None]+np.array([-1,0,1])
            assert np.array_equal(loc,sorted(x.bin25.unique()))
            p=x.groupby(['bin25','model'])[['called_left','pred_L','pred_C','pred_R']].mean()
            p=p.reindex(pd.MultiIndex.from_product([loc,MODELS])).values.reshape(len(loc),len(MODELS),4)
            assert np.isfinite(p).all() and np.allclose(p[:,:,1:].sum(2),1)
            setup[w]=loc,idx,p
        for trial in range(DRAWS+1):
            rng=np.random.default_rng([SEED,int(c[3:]),trial])
            targets={}
            for u in COLS:
                x=data[u] if trial==0 else sample(data[u],limit,rng)
                if trial:assert x.sum()==limit and np.all(x<=data[u])
                targets[u]=profiles(len(valid),pp,x,valid)
            for w,(loc,idx,p) in setup.items():
                t=np.stack([targets[u][w][idx] for u in COLS],axis=1)
                assert np.isfinite(t).all(),(c,w,trial)
                for k in ['flank','lowest']:
                    if k=='flank':
                        net=np.stack([p[:,:,0],1-p[:,:,0]],axis=-1)
                        y=t[:,:,[0,2]]
                    else:net=p[:,:,1:];y=t
                    y=winners(y.reshape(-1,y.shape[2])).reshape(y.shape)
                    common=dict(kb=w*25,metric=k,chrom=c,draw=trial)
                    if not trial:
                        for j,name in enumerate(COLS):
                            ref_sites.append(pd.DataFrame(dict(**common,bin25=loc,library=name,L=y[:,j,0],
                                                C=y[:,j,1] if k=='lowest' else np.nan,R=y[:,j,-1])))
                    for i,j in combinations(range(4),2):
                        a=np.mean(np.sum(y[:,i,:]*y[:,j,:],axis=1))
                        paired.append(dict(**common,first=COLS[i],second=COLS[j],agreement=a,n=len(loc)))
                    v=net@y.transpose(0,2,1)
                    z=v.mean(0)
                    for j,m in enumerate(MODELS):
                        fold=dict(**common,model=m)
                        overall.append(dict(**fold,n=len(loc),**dict(zip(COLS,z[j]))))
                        if not trial:
                            full.append(pd.DataFrame(dict(**fold,bin25=loc,**dict(zip(COLS,v[:,j,:].T)))))
        print(c,limit,flush=True)
    def save(z,name):z.to_csv(out/(name+'.csv'),index=False)
    pd.concat(ref_sites).to_csv(out/'positions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    save(pd.DataFrame(paired),'replicates')
    a=pd.DataFrame(overall)
    save(a,'library_chromosomes')
    z=a.groupby(['kb','metric','draw','model'],as_index=False)[COLS].mean()
    z['T']=(z.T1+z.T2)/2;z['C']=(z.C1+z.C4)/2;z['diff']=z['T']-z['C']
    save(z,'library_summary')
    scores=pd.concat(full,ignore_index=True)
    scores.to_csv(out/'agreements.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    effects=[]
    for (kb,k),df in scores.groupby(['kb','metric']):
        for width in [1,4]:
            rng=np.random.default_rng([SEED+8,kb,width]);n=10000
            tot=np.zeros((n+1,len(MODELS),4))
            for c,g in df.groupby('chrom'):
                with np.load(ROOT/'data/inputs'/('RPE_'+c+'.npz')) as f:
                    bins=np.unique(f['pp'][:,0]//(100*width))
                a=g.assign(group=g.bin25//(100*width))
                counts=a[a.model=='Normal'].groupby('group').size().reindex(bins,fill_value=0).values
                sums=a.groupby(['group','model'])[COLS].sum().reindex(pd.MultiIndex.from_product([bins,MODELS]),fill_value=0)
                weights=np.vstack([np.ones(len(bins)),rng.multinomial(len(bins),np.full(len(bins),1./len(bins)),size=n)])
                den=weights@counts
                x=(weights@sums.values.reshape(len(bins),-1)).reshape(n+1,len(MODELS),4)
                tot+=x/np.where(den>0,den,np.nan)[:,None,None]
            tot/=df.chrom.nunique()
            ctl=tot[:,:,:2].mean(axis=2)
            exp=tot[:,:,2:].mean(axis=2)
            vals=dict(C=ctl,T=exp,diff=exp-ctl,paired1=tot[:,:,2]-tot[:,:,0],paired2=tot[:,:,3]-tot[:,:,1])
            for q,x in vals.items():
                for ab,bb in CONTRASTS+[(t,'zero') for t in MODELS]:
                    v=x[:,MODELS.index(ab)]-(0 if bb=='zero' else x[:,MODELS.index(bb)])
                    lo,hi=np.nanquantile(v[1:],[.025,.975])
                    effects.append(dict(kb=kb,metric=k,Mb=2.5*width,comparison=q,first=ab,second=bb,delta=v[0],lo=lo,hi=hi,
                                        valid=np.isfinite(v[1:]).sum(),reps=n))
                    if bb=='zero' and q in ('C','T','diff'):
                        r=z[(z.model==ab)&(z.metric==k)&(z.kb==kb)&(z.draw==0)]
                        assert abs(v[0]-r.iloc[0][q])<1.e-10
    save(pd.DataFrame(effects),'library_effects')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'local_checks')
    p.add_argument('--out',type=Path,default=ROOT/'local_checks')
    a=p.parse_args()
    run(a.source,a.out)

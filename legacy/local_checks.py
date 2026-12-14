"""Post hoc position check at all eligible normal minima and common-support audit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from study import ROOT, COHORTS, SEEDS, sha, J, verified, read_arrays
from metrics import structural, ice, calls, blockprofiles, diamond
from linear import raw_predict, average
from evaluate import balance
MODELS=['Normal','Template','Linear','Off','Full','MSE','Profiled','Margins','Poisson']
CONTRASTS=[('Full','Off'),('Profiled','Off'),('Profiled','Margins'),('Poisson','Profiled')]
CONTRASTS.extend((m,b) for m in ['Full','Profiled'] for b in MODELS[:3])
SEED=[f's{x}' for x in SEEDS]

def maps(st,c):
    name=st+'_'+c+'.npz'
    nt=ROOT/'normal'
    et=ROOT/'evaluation'
    assert sha(nt/name)==J(nt/'NORMAL.json')['data'][name]
    assert sha(nt/'coeff.npz')==J(nt/'NORMAL.json')['data']['coeff.npz']
    assert sha(et/name)==J(et/'RECORD.json')['files'][name]
    z=read_arrays(nt/name)
    y=read_arrays(et/name)
    pars=read_arrays(nt/'coeff.npz') if st=='RPE' else z
    with np.load(verified('data/inputs/'+name)) as g:
        assert np.array_equal(z['pp'],g['pp']) and np.array_equal(z['N'],g['N'])
        valid=g['valid']
    pp=z['pp'].astype(int)
    assert np.array_equal(pp,y['pp'])
    m={('Normal','fixed'):z['N'],('Y','fixed'):y['Y']}
    d=pp[:,1]-pp[:,0]
    m['Template','fixed']=.5*(z['N']+average(z['N'],d)[d])
    for sd in SEED:m['Linear',sd]=raw_predict(z,pars[sd])
    for sub in ['predictions','poisson_predictions']:
        p=ROOT/sub
        assert sha(p/name)==J(p/'LOCK.json')['predictions'][name]
        with np.load(p/name) as a:
            assert np.array_equal(pp,a['pp'])
            for model in MODELS[3:]:
                if model+'_s7' in a.files:
                    for sd in SEED:m[model,sd]=a[model+'_'+sd]
    for model in MODELS[2:]:
        m[model,'mean3']=np.mean([m[model,sd] for sd in SEED],axis=0)
    return pp,valid,m

def winners(x):
    # Fractional decisions preserve all anchors when the minimum is tied.
    y=(x-x.min(1,keepdims=True)<=1.e-12).astype(float)
    return y/y.sum(1,keepdims=True)

def profile_from_ice(st,pp,b,blocks,n,w):
    y=np.full(n,np.nan)
    if st=='RPE':
        y=diamond(n,pp,b,w)[0]
    else:
        for k in blocks:
            sel=pp[:,0]//100==k
            y[100*k:100*k+100]=diamond(100,pp[sel]-100*k,b[sel],w)[0]
    idx=np.arange(n)%100
    return np.where((idx>=w)&(idx<100-w),y,np.nan)

def check(st,c,archive):
    pp,valid,m=maps(st,c)
    blocks=np.unique(pp[:,0]//100)
    b={k:balance(st,pp,valid,blocks,v) for k,v in m.items()}
    common=np.logical_and.reduce([np.isfinite(v) for v in b.values()])
    assert np.array_equal(common,np.isfinite(b['Y','fixed'])&np.isfinite(b['Normal','fixed']))
    errs=[];anchors=[];repeat=[];failed=[]
    for (model,sd),v in b.items():
        if model=='Y':continue
        ref=b['Y','fixed']
        ok=np.isfinite(v)&np.isfinite(ref)
        if model!='Normal':assert np.array_equal(ok,np.isfinite(ref))
        def rmse(mask):return np.sqrt(np.mean((v[mask]-ref[mask])**2))
        errs.append(dict(study=st,chrom=c,model=model,seed=sd,raw=len(v),valid=ok.sum(),common=common.sum(),
                         own_error=rmse(ok),common_error=rmse(common)))
    for w in [10,20]:
        a={k:profile_from_ice(st,pp,v,blocks,len(valid),w) for k,v in b.items()}
        n=a['Normal','fixed'];y=a['Y','fixed']
        ok=valid&np.isfinite(n)&np.isfinite(y)
        pos=np.array(sorted(calls(n,ok)))
        idx=pos[:,None]+np.array([-1,0,1])
        assert ok[idx].all() and (idx[:,0]//100==idx[:,2]//100).all()
        tr=y[idx];q3=winners(tr);q2=winners(tr[:,[0,2]])
        for (model,sd),v in a.items():
            if model=='Y':continue
            assert np.isfinite(v[ok]).all()
            sub=archive.query("study==@st and chrom==@c and model==@model and seed==@sd and kb==25*@w")
            assert len(sub)==1 and int(sub.iloc[0].budget)==len(pos)
            scr=structural(v,y,n,ok)
            assert abs(scr['f1']-sub.iloc[0].f1)<1e-10
            u=v[idx];p3=winners(u);p2=winners(u[:,[0,2]])
            if model=='Normal':assert np.all(p3[:,1]==1)
            df=pd.DataFrame(dict(study=st,chrom=c,model=model,seed=sd,kb=25*w,bin25=pos,block=pos//100,
                  flank=(q2*p2).sum(1),lowest=(q3*p3).sum(1),observed_left=q2[:,0],called_left=p2[:,0]))
            for j,k in enumerate(['L','C','R']):
                df['truth_'+k]=q3[:,j];df['pred_'+k]=p3[:,j];df['hit_'+k]=q3[:,j]*p3[:,j]
            anchors.append(df)
    if st=='RPE':
        curves={}
        for k,x in m.items():
            z,fail=blockprofiles(pp,valid,blocks,x)
            curves[k]=z
            failed.extend([dict(study=st,chrom=c,model=k[0],seed=k[1],block=i) for i in fail])
        if not failed:
            for w in [10,20]:
                n=curves['Normal','fixed'][w];y=curves['Y','fixed'][w]
                ok=valid&np.isfinite(n)&np.isfinite(y)
                for (model,sd),p in curves.items():
                    if model=='Y':continue
                    assert np.isfinite(p[w][ok]).all()
                    repeat.append(dict(study=st,model=model,seed=sd,chrom=c,kb=w*25,
                                       **structural(p[w],y,n,ok)))
    return errs,anchors,repeat,failed

def run(dest):
    dest.mkdir(parents=True,exist_ok=True)
    base=pd.read_csv(ROOT/'all_results/metrics.csv')
    store=[[],[],[],[]]
    for st,cc in COHORTS.items():
        for c in cc:
            items=check(st,c,base)
            for j,t in enumerate(items):store[j].extend(t)
            print(st,c,len(items[1]),'unbalanced',len(items[-1]),flush=True)
    def save(z,name):z.to_csv(dest/(name+'.csv'),index=False)
    errors=pd.DataFrame(store[0]);save(errors,'finite_support')
    def dropmean(t):return t[t.seed!='mean3'].copy()
    save(dropmean(errors).groupby(['study','model'],as_index=False).mean(numeric_only=True),'common')
    save(pd.DataFrame(store[3],columns=['study','chrom','model','seed','block']),'failures')
    if not store[3]:
        check2=pd.DataFrame(store[2]);save(check2,'by_block')
        z=['precision','recall','f1','fixed_budget_boundary_recall','shape','response_top20','response_spearman','response_rmse']
        def scores(v):return dropmean(v).groupby(['model','kb'])[z].mean()
        v=scores(check2)
        prev=scores(base[base.model.isin(MODELS)&(base.study=='RPE')])
        save(v.join(prev,rsuffix='_usual').join((v-prev).add_prefix('diff_')).reset_index(),'by_block_summary')
    x=pd.concat(store[1],ignore_index=True)
    x.to_csv(dest/'anchors.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    key=['study','kb','chrom','seed','model']
    t=x.groupby(key)[['lowest','flank','observed_left','called_left']].mean()
    t['count']=x.groupby(key).size()
    for k in ['L','C','R']:
        t['n_'+k]=x.groupby(key)['truth_'+k].sum()
        t['recall_'+k]=x.groupby(key)['hit_'+k].sum()/t['n_'+k]
    t['balanced']=t[['recall_L','recall_C','recall_R']].mean(axis=1,skipna=False)
    t=t.reset_index()
    save(t,'performance')
    z=dropmean(t).groupby(['study','kb','model'],as_index=False).mean(numeric_only=True)
    save(z,'summary')
    rng=np.random.default_rng(131226)
    nboot=10000;effects=[]
    for (st,kb),q in dropmean(x).groupby(['study','kb']):
        for width in [4,1]:
            tot=np.zeros((nboot,len(MODELS),2));nc=0
            for c,e in q.groupby('chrom'):
                nc+=1
                blocks=sorted(base_blocks[(st,c)] if (st,c) in base_blocks else e.block.unique())
                bins=sorted(set(b//width for b in blocks))
                hist=np.zeros((len(bins),len(MODELS),2))
                by=e.groupby(['bin25','block','model'],as_index=False)[['flank','lowest']].mean()
                by['group']=by.block//width
                count=by.query("model=='Normal'").groupby('group').size().reindex(bins,fill_value=0).values
                for i,m in enumerate(MODELS):
                    hit=by[by.model==m].groupby('group')[['flank','lowest']].sum().reindex(bins,fill_value=0).values
                    hist[:,i,:]=hit
                draws=rng.multinomial(len(bins),np.full(len(bins),1/len(bins)),size=nboot)
                den=draws@count
                num=draws@hist.reshape(len(bins),-1)
                tot+=num.reshape(nboot,len(MODELS),2)/np.where(den>0,den,np.nan)[:,None,None]
            tot/=nc
            means=z.query("study==@st and kb==@kb").set_index('model')
            for k,metric in enumerate(['flank','lowest']):
                for f,s in CONTRASTS+[(m,'zero') for m in MODELS]:
                    u=tot[:,MODELS.index(f),k]-(0 if s=='zero' else tot[:,MODELS.index(s),k])
                    est=means.loc[f,metric]-(0 if s=='zero' else means.loc[s,metric])
                    lo,hi=np.nanquantile(u,[.025,.975])
                    effects.append(dict(study=st,kb=kb,Mb=2.5*width,metric=metric,first=f,second=s,delta=est,
                                      lo=lo,hi=hi,valid=np.isfinite(u).sum(),reps=nboot))
    save(pd.DataFrame(effects),'effects')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'local_checks')
    args=p.parse_args()
    blocks=pd.read_csv(ROOT/'all_results/blocks.csv',usecols=['study','chrom','block'])
    base_blocks=blocks.groupby(['study','chrom']).block.unique().to_dict()
    run(args.out)

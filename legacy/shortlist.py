"""Audit the distribution of hits on the fixed, prediction-ranked lists at both scales."""
from pathlib import Path
import argparse,itertools
import numpy as np,pandas as pd
import libraries as lib, positions as pos
from study import ROOT,sha,J
L=['BlockShape','Profiled','Full','PairTotal','Poisson','Margins','BinShare','BlockTotal','Off','Linear','Template','Normal']
PAIRS=list(itertools.combinations(L,2))
DRAWS=10000
def read_combined(dirs,fn):
    out=[]
    for d in dirs:
        assert sha(d/fn)==J(d/'RESULTS.json')['tables'][fn]['sha256']
        x=pd.read_csv(d/fn)
        out.append(x[x.model.isin(L)].copy())
    z=pd.concat(out,ignore_index=True)
    return z
def lists(dirs,output):
    ev=read_combined(dirs,'events.csv.gz')
    ev=ev[ev.seed.isin(['mean3','fixed'])].copy()
    ev['seed']=ev.seed.replace('fixed','mean3')
    key=['study','kb','chrom','model']
    assert not ev.duplicated(key+['bin25']).any()
    m=read_combined(dirs,'metrics.csv')
    m=m[m.seed.isin(['mean3','fixed'])].copy().set_index(key)
    assert m.index.is_unique and len(m)==11*2*len(L)
    blocks=read_combined(dirs,'blocks.csv')
    b=blocks[blocks.seed.isin(['mean3','fixed'])].copy()
    assert not b.duplicated(key+['block']).any()
    counts=['budget_calls','budget_tp','truth']
    assert b.groupby(key)[counts].sum().equals(m[counts].sort_index())
    assert (b.groupby(key[:-1]+['block']).model.nunique()==len(L)).all()
    g=ev.assign(budget_calls=ev.fixed,budget_tp=ev.truth*ev.fixed).groupby(key)[counts].sum()
    assert g.equals(m[counts].sort_index())
    assert (g.groupby(level=[0,1,2]).budget_calls.nunique()==1).all()
    exact=[];overlaps=[];check=[]
    for (st,kb,ch),p in ev.groupby(key[:-1]):
        normal=p[p.model=='Normal']
        truth=set(normal[normal.truth==1].bin25)
        control=set(normal[normal.normal==1].bin25)
        ns=pos.nearest(truth,control)
        selected={}
        for method in L:
            u=p[p.model==method]
            assert set(u[u.truth==1].bin25)==truth and set(u[u.normal==1].bin25)==control
            fixed=set(u[u.fixed==1].bin25)
            assert len(fixed)==len(control)
            selected[method]=fixed
            ref=[{i for i in truth if min(ns[i],2)==j} for j in range(3)]
            common=[len(fixed & r) for r in ref]
            assert sum(common)==len(fixed & truth)
            exact.append(dict(study=st,kb=kb,chrom=ch,model=method,proposals=len(fixed),truth=len(truth),hits=sum(common),
                              same=common[0],one_bin=common[1],other=common[2],same_ref=len(ref[0]),one_ref=len(ref[1]),other_ref=len(ref[2])))
        for first,second in PAIRS:
            f,s=selected[first],selected[second]
            assert len(f-s)==len(s-f)
            overlaps.append(dict(study=st,kb=kb,chrom=ch,first=first,second=second,shared=len(f&s),
                         shared_hits=len(f&s&truth),replaced=len(f-s),gained_hits=len((f-s)&truth),lost_hits=len((s-f)&truth)))
    by=pd.DataFrame(exact)
    by.to_csv(output/'fixed_by_chromosome.csv',index=False)
    whole=by.drop(columns='chrom').groupby(['study','kb','model'],as_index=False).sum()
    whole['hit_fraction']=whole.hits/whole.proposals
    whole['recall']=whole.hits/whole.truth
    whole.to_csv(output/'fixed_counts.csv',index=False)
    change=pd.DataFrame(overlaps).drop(columns='chrom').groupby(['study','kb','first','second'],as_index=False).sum()
    change['net_hits']=change.gained_hits-change.lost_hits
    change.to_csv(output/'exchanges.csv',index=False)
    contrasts=[]
    indices=np.array([(L.index(x),L.index(y)) for x,y in PAIRS])
    for (st,kb),frame in b.groupby(['study','kb']):
        for n in (4,1):
            total=0
            for ch,group in frame.groupby('chrom'):
                rng=np.random.default_rng([lib.SEED+1,int(ch[3:]),n])
                k=['budget_calls','budget_tp']
                table=group.assign(group=group.block//n).groupby(['group','model'])[k].sum().unstack()
                t=table.reindex(columns=pd.MultiIndex.from_product([k,L])).to_numpy()
                assert np.isfinite(t).all()
                w=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=DRAWS)
                total=total+np.vstack([np.ones(len(t)),w])@t
            pooled=total.reshape(DRAWS+1,2,len(L))
            ratios=pooled[:,1,:]/pooled[:,0,:]
            assert np.isfinite(ratios).all()
            effect=ratios[:,indices[:,0]]-ratios[:,indices[:,1]]
            lo,hi=np.quantile(effect[1:],[.025,.975],axis=0)
            critical=float(np.quantile(abs(effect[1:]-effect[0]).max(axis=1),.95))
            for i,(a,r) in enumerate(PAIRS):
                v=effect[0,i]
                contrasts.append(dict(study=st,kb=kb,group_mb=n*2.5,first=a,second=r,delta=v,
                   lo=lo[i],hi=hi[i],simultaneous_lo=v-critical,simultaneous_hi=v+critical,draws=DRAWS))
    effects=pd.DataFrame(contrasts)
    assert len(effects)==528
    effects.to_csv(output/'hit_intervals.csv',index=False)
    cross=effects.merge(change).merge(whole[['study','kb','model','proposals']].rename(columns={'model':'first'}))
    assert len(cross)==len(effects) and np.allclose(cross.delta,cross.net_hits/cross.proposals)
    print(whole.query('kb==250')[['study','model','proposals','hits','same','one_bin','other']].to_string(index=False),flush=True)
    return ev
def run(other,out):
    out.mkdir(exist_ok=True,parents=True)
    e=lists([ROOT/'all_results',other],out)
    z=e[(e.study=='RPE')&(e.fixed==1)][['kb','chrom','bin25','model','seed']].copy()
    z=z.sort_values(['kb','chrom','model','seed','bin25'])
    z.to_csv(out/'proposals.csv',index=False)
    lib.METHODS[:]=L
    lib.CONTRAST[:]=PAIRS
    s=lib.evaluate(z,None,out)
    lib.bootstrap(s,out)
    pos.check(out,e,out)
    assert len(s)==len(L)*(900+501)
    print('Completed 12 fixed lists, two half-windows and 66 pairwise contrasts in each setting',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nested',type=Path,default=ROOT/'nested_results')
    p.add_argument('--out',type=Path,default=ROOT/'computed/screen')
    args=p.parse_args()
    run(args.nested,args.out)

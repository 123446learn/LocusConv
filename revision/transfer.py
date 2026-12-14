"""Fixed lists and default calls are different endpoints. Recover both from archived events.
Usage: python transfer.py Electronic_tables.zip --out checks
No refitting, reselection of cutoffs or genomic inputs. All contrasts are other minus PB.
"""
from pathlib import Path
import argparse, io, hashlib, json, zipfile
import numpy as np
import pandas as pd
MODELS=['BlockShape','Linear','Template','Off','Profiled','BinShare','BlockTotal','PairTotal','Margins','Poisson','Full','Normal']
STUDIES=['RPE','H9']
GROUPS=['same','adjacent','other']
DRAWS=10000
SEED=171214
def read(z,k):
    return pd.read_csv(io.BytesIO(z.read(k)),compression='gzip' if k.endswith('.gz') else None,encoding='utf-8-sig',float_precision='round_trip')
def joined(z,f):
    q=pd.concat([read(z,d+'/'+f) for d in ('all_results','nested_results')],ignore_index=True)
    return q[q.model.isin(MODELS)].copy()
def collect(z):
    """Build one array per chromosome with the original block roster, even if no calls."""
    ev=joined(z,'events.csv.gz')
    bl=joined(z,'blocks.csv')
    met=joined(z,'metrics.csv')
    bychr=read(z,'summaries/screen/fixed_by_chromosome.csv').set_index(['study','kb','chrom','model'])
    summary=pd.concat([read(z,'summaries/'+d+'/macro.csv') for d in ('final','nested')]).query('model in @MODELS')
    ev['block']=ev.bin25//100
    keys=['study','kb','chrom']
    assert not ev.duplicated(keys+['model','seed','bin25']).any()
    events={k:v for k,v in ev.groupby(keys)}
    blocks={k:v for k,v in bl.groupby(keys)}
    metrics=met.set_index(keys+['model','seed'])
    data={};records=[]
    for key,v in sorted(events.items()):
        st,kb,ch=key
        blocks_k=blocks[key]
        ids=np.sort(blocks_k.block.unique())
        normal=v[v.model=='Normal']
        assert set(normal.seed)=={'fixed'}
        refs=normal.loc[normal.truth==1,'bin25'].to_numpy(dtype=int)
        anchors=normal.loc[normal.normal==1,'bin25'].to_numpy(dtype=int)
        strata={t:min(2,min((abs(t-s) for s in anchors if t//100==s//100),default=999)) for t in refs}
        rb=np.zeros((len(ids),3),int)
        idx={p:k for k,p in enumerate(ids)}
        for t,g in strata.items():rb[idx[t//100],g]+=1
        assert rb.sum()==len(refs)
        # predictions on the mean map for the fixed-list analysis
        fixed=np.zeros((len(ids),len(MODELS),3),np.int64)
        deflt=np.zeros((len(ids),len(MODELS),3,4),np.int64)
        calls=np.zeros((len(ids),len(MODELS)),np.int64)
        b_tables={k:b.set_index('block').loc[ids] for k,b in blocks_k.groupby(['model','seed'])}
        actual=set()
        for (m,sd),u in v.groupby(['model','seed']):
            actual.add((m,sd));mi=MODELS.index(m)
            assert set(u[u.truth==1].bin25)==set(refs)
            assert set(u[u.normal==1].bin25)==set(anchors)
            diag=b_tables[m,sd]
            truth=u[u.truth==1]
            tmp=metrics.loc[key+(m,sd)]
            assert diag.truth.sum()==len(refs)==int(tmp.truth)
            assert np.array_equal(diag.truth.values,rb.sum(axis=1))
            def count(col):
                h=np.zeros_like(rb)
                for ti in truth.loc[truth[col]==1,'bin25']:
                    h[idx[ti//100],strata[ti]]+=1
                n=u.groupby('block')[col].sum().reindex(ids,fill_value=0).to_numpy()
                return h,n
            h,n=count('default')
            assert np.array_equal(n,diag.calls.to_numpy()) and np.array_equal(h.sum(axis=1),diag.tp.to_numpy())
            assert abs(2*h.sum()/(n.sum()+len(refs))-tmp.f1)<1e-12
            if sd in ('mean3','fixed'):
                g,c=count('fixed')
                assert np.array_equal(c,diag.budget_calls.to_numpy()) and np.array_equal(g.sum(axis=1),diag.budget_tp.to_numpy())
                assert int(c.sum())==len(anchors)
                old=bychr.loc[key+(m,)]
                assert np.array_equal(old[['same','one_bin','other']].values,g.sum(axis=0))
                assert np.array_equal(old[['same_ref','one_ref','other_ref']].values,rb.sum(axis=0))
                fixed[:,mi]=g;calls[:,mi]=c
            if sd!='mean3':
                for j in (range(3) if sd=='fixed' else [['s7','s17','s29'].index(sd)]):
                    deflt[:,mi,j,:3]=h
                    deflt[:,mi,j,3]=n
            records.append(dict(study=st,kb=kb,chrom=ch,model=m,seed=sd,**dict(zip(['truth_'+a for a in GROUPS],rb.sum(axis=0).tolist())),
                **dict(zip(['hits_'+a for a in GROUPS],h.sum(axis=0).tolist())),calls=int(n.sum()),f1=tmp.f1))
        for m in MODELS:
            allowed={'fixed'} if m in ('Template','Normal') else {'mean3','s7','s17','s29'}
            assert {s for t,s in actual if t==m}==allowed
        data[key]=(ids,rb,fixed,deflt,calls)
    rec=pd.DataFrame(records)
    act=rec[rec.seed!='mean3'].groupby(['study','kb','model']).f1.mean()
    assert len(act)==48 and len(data)==22
    for item in summary.itertuples():
        assert abs(act.loc[item.study,item.kb,item.model]-item.f1)<1e-12
    return data,rec
def pack(data,st,kb,n,draws=DRAWS,omit=None):
    """Each group is sampled jointly over models and seeds, within chromosome."""
    pos=[k for k in sorted(data) if k[:2]==(st,kb) and k[2]!=omit]
    tot=hits=contrib=quota=0
    for key in pos:
        idx,r,f,d,c=data[key]
        groups,inverse=np.unique(idx//n,return_inverse=True)
        count=len(groups)
        rng=np.random.default_rng([SEED,STUDIES.index(st),kb,n,int(key[2][3:])])
        w=np.vstack([np.ones(count,dtype=int),rng.multinomial(count,np.full(count,1/count),size=draws)])[:,inverse]
        def mul(x):return (w@x.reshape(len(r),-1)).reshape((draws+1,)+x.shape[1:])
        t=mul(r); h=mul(f); a=mul(d); b=mul(c)
        assert np.all(h<=t[:,None,:])
        den=t.sum(axis=1)[:,None,None]+a[:,:,:,3]
        assert (den>0).all()
        f1=(2*a[:,:,:,:3]/den[:,:,:,None]).mean(axis=2)
        tot=tot+t;hits=hits+h;contrib=contrib+f1/len(pos);quota=quota+b
    assert (tot>0).all(),(st,kb,n)
    weights=tot/tot.sum(axis=1,keepdims=True)
    return dict(w=weights,r=hits/tot[:,None,:],f1=contrib,calls=quota,hits=hits,t=tot)
def compare(a,b):
    """Difference in pooled fixed-budget recall gaps: rates at common composition plus composition."""
    l,r=a['r'],b['r']
    g0=l[:,1:]-l[:,0:1]; g1=r[:,1:]-r[:,0:1]
    w0=a['w'][:,None,:];w1=b['w'][:,None,:]
    mid=(w0+w1)*.5
    rates=mid*(g1-g0)
    mix=.5*(g1+g0)*(w1-w0)
    x0=g0*w0;x1=g1*w1
    assert np.allclose(x1-x0,mix+rates,atol=1e-12,rtol=0)
    m={'change':x1-x0,'mix':mix,'within':rates,
       'RPE':x0,'H9':x1,'RPE_mid':g0*mid,'H9_mid':g1*mid,
       'RPE_on_H9_mix':g0*w1,'H9_on_RPE_mix':g1*w0}
    for st,v in zip(STUDIES,(a,b)):
        m[st+'_F1']=v['f1'][:,1:]-v['f1'][:,:1]
    return m
def values(u):
    return np.concatenate([u.sum(axis=2,keepdims=True),u],axis=2)
def intervals(results,kb,n):
    cross=['change','mix','within']
    separate=['RPE','H9','RPE_mid','H9_mid','RPE_on_H9_mix','H9_on_RPE_mix','RPE_F1','H9_F1']
    primary=['Linear','Template']
    def radius(v):
        return float(np.quantile(abs(v[1:]-v[0]).reshape(len(v)-1,-1).max(axis=1),.95))
    # Fixed families of two baseline comparisons per scale and group size.
    # Within cross: 2 comparators x 3 components; within an endpoint: 2 comparators.
    out=[]
    for fields in [cross]+[[f] for f in separate]:
        combined=np.stack([values(results[k])[:,:2] for k in fields],axis=2)
        crit=radius(combined[:,:,:,0])
        group_crit=radius(combined[:,:,:,1:])
        for field in fields:
            x=values(results[field]); z=x[0]; l,h=np.quantile(x[1:],[.025,.975],axis=0)
            for i,m in enumerate(MODELS[1:]):
                for j,g in enumerate(['all']+GROUPS):
                    gap=z[i,j]; joint=crit if not j else group_crit
                    out.append(dict(kb=kb,group_mb=n*2.5,first=m,second='BlockShape',quantity=field,stratum=g,estimate=gap,
                        lo=l[i,j],hi=h[i,j],joint_lo=gap-joint if m in primary else None,joint_hi=gap+joint if m in primary else None,
                        family_size=(len(fields)*2*(3 if j else 1)) if m in primary else 0,draws=DRAWS))
    return out
def broader(a,b,kb,n):
    """Selection sensitivity: cover the two normal baselines against all 8 factorial settings."""
    factorial=['Off','BlockTotal','BinShare','Margins','Profiled','PairTotal','BlockShape','Poisson']
    coupled=[(m,f) for m in ('Linear','Template') for f in factorial]
    fwd=np.array([MODELS.index(m) for m,f in coupled]); alt=np.array([MODELS.index(f) for m,f in coupled])
    def contrasts(z,g):return z[g][:,fwd]-z[g][:,alt]
    g0=contrasts(a,'r');g1=contrasts(b,'r')
    w0=a['w'][:,None,:]; w1=b['w'][:,None,:];mid=.5*(w0+w1)
    m={'change':w1*g1-w0*g0,'mix':(w1-w0)*.5*(g1+g0),'within':mid*(g1-g0),
       'RPE':g0*w0,'H9':g1*w1,'RPE_mid':g0*mid,'H9_mid':g1*mid,
       'RPE_F1':contrasts(a,'f1'),'H9_F1':contrasts(b,'f1')}
    rows=[]
    for fields in [['change','mix','within'],['RPE'],['H9'],['RPE_mid'],['H9_mid'],['RPE_F1'],['H9_F1']]:
        arr=np.stack([values(m[f]) for f in fields],axis=1)
        for sub,labels in [(slice(0,1),['all']),(slice(1,4),GROUPS)]:
            x=arr[:,:,:,sub]
            width=float(np.quantile(abs(x[1:]-x[0]).reshape(len(x)-1,-1).max(axis=1),.95))
            for j,quantity in enumerate(fields):
                for i,(first,second) in enumerate(coupled):
                    for g,label in enumerate(labels):
                        v=x[0,j,i,g]
                        rows.append(dict(kb=kb,group_mb=n*2.5,first=first,second=second,quantity=quantity,
                           stratum=label,estimate=v,joint_lo=v-width,joint_hi=v+width,
                           family_size=len(labels)*len(fields)*len(coupled),draws=DRAWS))
    return rows
def main(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(src) as z:
        data,default_rows=collect(z)
    out=[];jack=[];counts=[];wide=[]
    for kb in (250,500):
        for n in (4,1):
            a,b=[pack(data,st,kb,n) for st in STUDIES]
            res=compare(a,b)
            out.extend(intervals(res,kb,n));wide.extend(broader(a,b,kb,n))
            if n==4:
                for st,x in zip(STUDIES,(a,b)):
                    for i,m in enumerate(MODELS):
                        for j,g in enumerate(GROUPS):
                            counts.append(dict(study=st,kb=kb,model=m,stratum=g,all_proposals=x['calls'][0,i],
                             n=x['t'][0,j],hits=x['hits'][0,i,j],recall=x['r'][0,i,j],reference_fraction=x['w'][0,j],f1_contribution=x['f1'][0,i,j]))
                for key in sorted(k for k in data if k[1]==kb):
                    st,_,ch=key
                    rem=[pack(data,s,kb,n,0,ch if st==s else None) for s in STUDIES]
                    m=compare(*rem)
                    for field,arr in m.items():
                        for i,j in enumerate(MODELS[1:]):
                            jack.append(dict(kb=kb,omit_study=st,omit_chrom=ch,first=j,second='BlockShape',quantity=field,estimate=arr[0,i].sum()))
    def save(df,k):df.to_csv(dest/(k+'.csv'),index=False,lineterminator='\n')
    save(default_rows,'calls');save(pd.DataFrame(counts),'strata')
    save(pd.DataFrame(jack),'omit_chromosome')
    d=pd.DataFrame(out)
    assert d.shape[0]==1936 and not d.duplicated(['kb','group_mb','first','quantity','stratum']).any()
    save(d,'contrast')
    all8=pd.DataFrame(wide)
    save(all8,'all_settings')
    match=all8.query("second=='BlockShape'").merge(d,on=['kb','group_mb','first','second','quantity','stratum'])
    assert len(match)==2*2*2*9*4 and np.max(abs(match.estimate_x-match.estimate_y))<1e-12
    print(d.query("kb==250 and group_mb==10 and stratum=='all' and first in ['Linear','Template']")[['first','quantity','estimate','joint_lo','joint_hi']].round(5).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('tables',type=Path);ap.add_argument('--out',type=Path,default=Path('transfer'))
    a=ap.parse_args(); main(a.tables,a.out)

"""Independent arithmetic and solver checks for the two application tables.
Usage: python independent.py --tables Electronic_tables.zip --root path/to/results
The root must contain transfer/, flight_inputs/, flights/ and graph/.
"""
from pathlib import Path
import csv,io,json,zipfile,hashlib,calendar,argparse
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import kl_div
def read(p):return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')
def verify_transfer(zfile,root):
    with zipfile.ZipFile(zfile) as z:
        table=read(io.BytesIO(z.read('summaries/screen/fixed_by_chromosome.csv')))
        macros=pd.concat([read(io.BytesIO(z.read('summaries/'+d+'/macro.csv'))) for d in ('nested','final')])
        seed_ref=read(io.BytesIO(z.read('summaries/term_support/strata_model.csv')))
    d=root/'transfer'
    wide=read(d/'all_settings.csv')
    calc=read(d/'contrast.csv');leave=read(d/'omit_chromosome.csv')
    strata=read(d/'strata.csv')
    counts=read(d/'calls.csv')
    check=[]
    for row in macros.itertuples():
        q=strata[(strata.study==row.study)&(strata.model==row.model)&(strata.kb==row.kb)]
        if len(q): check.append(q.f1_contribution.sum()-row.f1)
    assert len(check)>=48
    for i,s in enumerate(['same','adjacent','other']):
        match=counts.merge(seed_ref[seed_ref.group==i],how='inner',on=['study','kb','chrom','model','seed'],suffixes=('','_old'))
        assert len(match)>=200
        assert np.array_equal(match['hits_'+s],match.hits) and np.array_equal(match['truth_'+s],match.ref)
    # Recreate F1 contributions from independent integer tables by first averaging
    # seeds within chromosomes, then giving each chromosome equal weight.
    k=['kb','study','model'];aux=counts[counts.seed!='mean3'].copy()
    types=['same','adjacent','other']
    n=aux[['truth_'+j for j in types]].sum(axis=1)
    for t in types:aux[t]=2*aux['hits_'+t]/(n+aux.calls)
    base=aux.groupby(k+['chrom'])[types].mean().groupby(level=[0,1,2]).mean()
    pooled=table.groupby(k).sum(numeric_only=True)
    allowed=[m for m in pooled.index.get_level_values(2).unique()]
    diffs=[];jack=[]
    def row(q,kb,st,m):
        t=q.loc[kb,st,m]
        hit=t[['same','one_bin','other']].to_numpy(float)
        ref=t[['same_ref','one_ref','other_ref']].to_numpy(float)
        return hit/ref,ref/ref.sum()
    def components(q,kb,u,v):
        r0,w0=row(q,kb,'RPE',u);r1,w1=row(q,kb,'H9',u)
        s0,z0=row(q,kb,'RPE',v);s1,z1=row(q,kb,'H9',v)
        assert np.array_equal(z0,w0) and np.array_equal(z1,w1)
        a=r0-s0;b=r1-s1
        # Average two possible sequential standardizations.
        ro=a*w0; hn=b*w1; cross0=a*w1; cross1=b*w0
        pairs={'RPE':ro,'H9':hn,'change':hn-ro,'RPE_on_H9_mix':cross0,'H9_on_RPE_mix':cross1,
             'mix':((cross0-ro)+(hn-cross1))/2,'within':((cross1-ro)+(hn-cross0))/2,
             'RPE_mid':(ro+cross0)/2,'H9_mid':(hn+cross1)/2}
        return pairs
    allq={}
    for kb in (250,500):
        for u in allowed:
            for v in allowed:
                if u==v:continue
                ps=components(pooled,kb,u,v)
                for st in ('RPE','H9'):ps[st+'_F1']=(base.loc[kb,st,u]-base.loc[kb,st,v]).to_numpy()
                allq[kb,u,v]=ps
    for df in (wide,calc):
        for r in df.itertuples():
            t=allq[r.kb,r.first,r.second][r.quantity]
            diffs.append((t.sum() if r.stratum=='all' else t[types.index(r.stratum)])-r.estimate)
            if r.family_size>0:assert abs((r.joint_lo+r.joint_hi)*.5-r.estimate)<1e-12
    for (st,ch),part in leave.groupby(['omit_study','omit_chrom']):
        keep=table[(table.study!=st)|(table.chrom!=ch)].groupby(k).sum(numeric_only=True)
        sub=aux[(aux.study!=st)|(aux.chrom!=ch)].groupby(k+['chrom'])[types].mean().groupby(level=[0,1,2]).mean()
        for (kb,u),seg in part.groupby(['kb','first']):
            ps=components(keep,kb,u,'BlockShape')
            for s in ('RPE','H9'):ps[s+'_F1']=(sub.loc[kb,s,u]-sub.loc[kb,s,'BlockShape']).to_numpy()
            for rr in seg.itertuples():jack.append(ps[rr.quantity].sum()-rr.estimate)
    error=float(np.max(np.abs(diffs+jack+check)))
    assert error<1e-12 and len(diffs)==4240 and len(jack)==2662
    return dict(contrast_estimates=len(diffs),omissions=len(jack),macro_agreements=len(check),max_error=error)
def ipf(obs,mu):
    x=mu.copy()
    for _ in range(2000):
        x*=obs.sum(axis=1)[:,None]/x.sum(axis=1)[:,None]
        x*=obs.sum(axis=0)[None,:]/x.sum(axis=0)[None,:]
        if np.max(np.abs(x.sum(axis=1)-obs.sum(axis=1)))<1.e-9:return x
    raise ValueError('IPF')
def calc(y,m):
    f=ipf(y,m);u=m*(y.sum()/m.sum())
    return np.asarray([kl_div(b,c).sum() for b,c in [(y,f),(f,u),(u,m),(y,m)]])
def verify_flights(root):
    src=root/'flight_inputs';res=root/'flights'
    info=json.loads((src/'provenance.json').read_text(encoding='utf-8'))
    raw={};err=[];prediction=[];opt=[]
    expected=read(res/'monthly.csv')
    agg=read(res/'held_out.csv')
    fit=json.loads((res/'fit.json').read_text(encoding='utf-8'))['models']
    for t in range(1,13):
        p=src/f'month_{t:02d}.csv'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==info['files'][p.name]
        raw[t]=read(p).iloc[:,1:].to_numpy(float)
        assert info['monthly'][t-1]['n']==raw[t].sum()
    assert sum(a.sum() for a in raw.values())==336776
    cols=['pair','share','total','full']
    for mode in ('raw','calendar'):
        def pred(t,b):
            x=raw[t-1]+.5
            a=np.outer(x.sum(axis=1),x.sum(axis=0))/x.sum()
            factor=1 if mode=='raw' else calendar.monthrange(2013,t)[1]/calendar.monthrange(2013,t-1)[1]
            return np.power(a,1-b)*np.power(x,b)*factor
        for k in ['poisson','pair']:
            def function(beta):
                loss=0
                for t in range(2,7):
                    y=raw[t];m=pred(t,beta)
                    loss+=kl_div(y,m if k=='poisson' else ipf(y,m)).sum()
                return loss
            s=minimize_scalar(function,bounds=(0.,2.),method='bounded',options=dict(xatol=1e-11))
            assert s.success
            opt.append(abs(s.x-fit[mode][k]))
        for k,slope in fit[mode].items():
            per=[]
            for t in range(7,13):
                y=raw[t];m=pred(t,slope)
                f=read(res/f'forecast_{t:02d}.csv')
                observed=f[(f.model==k)&(f.exposure==mode)].prediction.to_numpy()
                prediction.append(abs(m.ravel()-observed).max())
                loss=calc(y,m)
                wanted=expected.query('model==@k and exposure==@mode and month==@t').iloc[0]
                per.append(loss)
                err.extend((loss-wanted[cols].to_numpy(float))/y.sum())
            weighted=1000*np.asarray(per).sum(axis=0)/sum(raw[t].sum() for t in range(7,13))
            ref=agg.query('model==@k and exposure==@mode').iloc[0]
            err.extend(weighted-ref[cols].to_numpy(float))
    assert max(abs(np.array(err)))<1e-8 and max(prediction)<1e-9 and max(opt)<1e-6
    return dict(values=len(err),max_err=float(max(abs(np.asarray(err)))),prediction_max_abs=float(max(prediction)),max_slope_difference=float(max(opt)))
def main(tables,root):
    stats=dict(flights=verify_flights(root),transfer=verify_transfer(tables,root))
    print(json.dumps(stats,indent=2))
    (root/'audit.json').write_bytes((json.dumps(stats,indent=2)+'\n').encode('ascii'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tables',required=True,type=Path);p.add_argument('--root',type=Path,required=True)
    arg=p.parse_args();main(arg.tables,arg.root)

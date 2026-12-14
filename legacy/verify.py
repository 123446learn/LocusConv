"""Check file integrity and reconstruct the numbers used in the four main tables."""
import json,hashlib,argparse,os
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
S=ROOT/'summaries';C=S/'context'
scores=['precision','recall','f1','shape','fixed_budget_boundary_recall','response_spearman','response_rmse','response_top20']
counts=['truth','calls','tp','budget_tp','budget_calls']
sets={}
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check(x,y,key):
    a=np.asarray(x,dtype='d');b=np.asarray(y,dtype='d')
    if a.shape!=b.shape or not np.allclose(a,b,atol=1.e-10,rtol=1.e-12,equal_nan=True):raise ValueError(key)
    sets[key]=int(a.size)
def csv(d,n):
    return pd.read_csv(d/(n+'.csv'))
def audit_hashes():
    files=json.loads((ROOT/'SHA256.json').read_text(encoding='utf-8'))
    for k,h in files.items():
        p=(ROOT/k).resolve()
        if not p.is_relative_to(ROOT) or sha(p)!=h:raise ValueError(k)
    print('Verified',len(files),'files',flush=True)
    return len(files)
def group_compare(a,b,key,vars,n):
    merged=b[key+vars].merge(a[key+vars],on=key,how='left',validate='1:1',indicator=True)
    if not merged._merge.eq('both').all():raise ValueError(n+' unmatched keys')
    check(merged[[v+'_x' for v in vars]],merged[[v+'_y' for v in vars]],n)
def recover_scores(v,n):
    x=v[v.f1.notna()]
    check(x.precision,x.tp/x.calls,n+' precision')
    check(x.recall,x.tp/x.truth,n+' recall')
    check(x.f1,2*x.tp/(x.truth+x.calls),n+' f1')
    check(v.fixed_budget_boundary_recall,v.budget_tp/v.truth,n+' quota')
def grid(d):
    x=csv(d,'metrics');b=csv(d,'blocks');p=csv(d,'distances');events=pd.read_csv(d/'events.csv.gz')
    k=['study','chrom','model','seed','kb']
    recover_scores(x,d.name)
    group_compare(b.groupby(k)[counts].sum().reset_index(),x,k,counts,d.name+' blocks')
    ev=events.assign(tp=events.truth*events.default,budget_tp=events.truth*events.fixed,calls=events.default,budget_calls=events.fixed)
    group_compare(ev.groupby(k)[counts].sum().reset_index(),x,k,counts,d.name+' events')
    g=p.groupby(k[:-1])
    assert (g.kb.nunique()==37).all() and len(p)*2==len(x)*37
    group_compare(g.r.mean().rename('distance_pcc').reset_index(),x[x.kb==250],k[:-1],['distance_pcc'],d.name+' contact')
    return x
def aggregate(t,keys):return t[t.seed!='mean3'].groupby(keys).mean(numeric_only=True).reset_index()
def main(out):
    nf=audit_hashes()
    out.mkdir(parents=True,exist_ok=True)
    core=grid(ROOT/'all_results');obj=grid(ROOT/'objective_results');pool=grid(ROOT/'pool_results')
    nested=grid(ROOT/'nested_results')
    assert (len(core),len(obj),len(pool),len(nested))==(1980,264,1056,352)
    blocks=csv(C,'block_roster').query("status=='ok'")
    hblocks=csv(C,'H9_normal_blocks').query("status=='ok'")
    fit=set()
    for k in [1,2,3]:
        folder=ROOT/'data'/f'fold{k}'
        for c in ['chr4','chr11']:
            with np.load(folder/(c+'_fit.npz')) as z:
                for i,j in z['pairs']:fit.add((c,int(i),int(j)))
    support=[['RPE fit',len({(c,i//100) for c,i,j in fit}),len(fit),np.nan]]
    for st,t in [('RPE',blocks),('H9',hblocks)]:
        v=core.query("study==@st and model=='Normal' and kb==250")
        group_compare(t.groupby('chrom').agg(blocks=('block','size'),n_pairs=('pairs','sum')).reset_index(),v,['chrom'],['blocks','n_pairs'],st+' support')
        support.append([st,len(t),t.pairs.sum(),v.truth.sum()])
    support=pd.DataFrame(support,columns=['study','blocks','pairs','boundaries'])
    check(support.iloc[:,1:],[[27,77955,np.nan],[213,616838,889],[266,783621,1289]],'Table 1')
    support.to_csv(out/'Table_1.csv',index=False)
    full=pd.concat([core,obj,nested],ignore_index=True)
    key=['study','kb','model'];fields=scores+['distance_pcc','matrix_rmse']
    m=aggregate(full,key)
    for name in ['final','objectives','nested']:group_compare(m,csv(S/name,'macro'),key,fields,'Table 2 '+name)
    m[(m.kb==250)&m.model.isin(['Off','Full','Profiled','BinShare','BlockTotal','BlockShape','PairTotal','Margins','Poisson','Normal','Template','Linear'])][key+fields].to_csv(out/'Table_2.csv',index=False)
    rows=[]
    for n,st,arms in [('encoder','RPE',['Mixed','ChromMixed','CNNMixed']),('encoder_direct','RPE',['NeuralDirect']),
                      ('factor','RPE',['FirstOff','FirstOn','PoolOff','PoolOn']),('H9','H9',['Mixed','CNNMixed','ChromMixed'])]:
        x=csv(C,n+'_metrics');x=x[x.model.isin(arms)]
        recover_scores(x,n)
        blocks=csv(C,n+'_block_counts')
        keys=['model','chrom','seed','kb']
        group_compare(blocks.groupby(keys)[counts].sum().reset_index(),x,keys,counts,n+' block totals')
        rows.append(x.assign(study=st))
    t=aggregate(pd.concat(rows),key)
    for st,n in [('RPE','encoder_combined_summary'),('H9','H9_summary')]:
        z=csv(C,n).query("seed=='seed_mean'").assign(study=st)
        keep=t.query("study==@st and model in ['Mixed','ChromMixed','CNNMixed','NeuralDirect']")
        group_compare(z,keep,key,scores,'Table 3 '+st)
    t[t.kb==250][key+scores].to_csv(out/'Table_3.csv',index=False)
    for prefix in ['adapt','factorial']:
        raw=csv(C,prefix+'_metrics')
        recover_scores(raw,prefix)
        k=['chrom','kb','panel','seed','model']
        b=pd.read_csv(S/'h9_blocks'/(prefix+'_counts.csv.gz'))
        if prefix=='adapt':previous=b
        else:
            shared=set(raw.model)-set(b.model)
            assert shared=={'Local','Transfer','NoPosition','Mirror','LinearLocal','RawSource'}
            b=pd.concat([previous[previous.model.isin(shared)],b],ignore_index=True)
        group_compare(b.groupby(k)[counts].sum().reset_index(),raw,k,counts,prefix+' block totals')
        raw['budget_name']=raw.panel.str[0].map({'Z':'Zero','P':'10Mb','Q':'40Mb','A':'All'})
        kk=['budget_name','kb','model'];tab=aggregate(raw,kk)
        comp=csv(C,prefix+'_complete_scores')
        group_compare(tab,comp,kk,fields,'Table 4 '+prefix)
        if prefix=='adapt':
            keep=tab[(tab.kb==250)&(((tab.budget_name=='Zero') & tab.model.isin(['Mixed','Template','Linear'])) |
                                   ((tab.budget_name=='10Mb') & tab.model.isin(['Neighbors','Spatial','LinearLocal'])))]
            keep[kk+scores].to_csv(out/'Table_4.csv',index=False)
    print('Checked unrounded measures and component counts in all four main tables')
    report=dict(checked_files=nf,scalar_comparisons=sum(sets.values()),checks=sets)
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['scalar_comparisons'],'scalar comparisons, including equality of missing values')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'computed/verification')
    main(p.parse_args().out)

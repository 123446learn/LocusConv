"""Attribute squared log contact errors to differences between and within separations."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from study import ROOT,HERE,COHORTS,SEEDS,sha,J,write
from infer import predict
BATCHES={'':['Off','Poisson'],'poisson_':['Profiled','Margins'],'nested_':['BinShare','BlockTotal','BlockShape','PairTotal']}
def paths(directory,source,nested):
    locations={}
    for key,methods in BATCHES.items():
        if source is None:
            dest=directory/(key+'predictions')
            if not (dest/'LOCK.json').exists():
                predict(list(COHORTS),None,methods,ROOT/(key+'weights'),dest,'cpu')
        else:
            dest=(nested if key=='nested_' else source)/(key+'predictions')
        lock=J(dest/'LOCK.json')
        assert set(methods)<=set(lock['models']) and len(lock['predictions'])==11
        if source is None:
            assert lock['device']=='cpu' and set(lock['models'])==set(methods)
            assert all(sha(HERE/k)==h for k,h in lock['code'].items())
            assert all(sha(ROOT/(key+'weights')/k)==h for k,h in lock['weights'].items())
        for file,h in lock['predictions'].items():assert sha(dest/file)==h
        for file,h in lock['inputs'].items():assert sha(ROOT/'data/inputs'/file)==h
        locations[key]=dest
    return locations
def build(where,source,other):
    where.mkdir(exist_ok=True,parents=True)
    dirs=paths(where.parent/'intensity_maps',source,other)
    details=[];all_rows=[]
    for st,chroms in COHORTS.items():
        for c in chroms:
            nm=f'{st}_{c}.npz'
            reference=ROOT/'evaluation'/nm
            assert sha(reference)==J(reference.parent/'RECORD.json')['files'][nm]
            with np.load(reference,allow_pickle=False) as z:
                truth=np.log1p(z['Y']);pp=z['pp']
            dist=(pp[:,1]-pp[:,0]).astype('i')
            assert np.array_equal(np.unique(dist),np.arange(2,39))
            n=np.bincount(dist,minlength=39)
            def acc(x):return np.bincount(dist,weights=x,minlength=39)
            def avg(x):return acc(x)/np.maximum(1,n)
            ref=avg(truth)
            for key,ms in BATCHES.items():
                with np.load(dirs[key]/nm,allow_pickle=False) as d:
                    assert np.array_equal(d['pp'],pp)
                    for name in ms:
                        for seed in SEEDS:
                            meta=dict(study=st,chrom=c,model=name,seed=f's{seed}')
                            p=np.log1p(d[name+f'_s{seed}'])
                            residual=p-truth
                            bias=avg(residual)
                            total=acc(residual**2)
                            within=acc((residual-bias[dist])**2)
                            between=n*bias**2
                            assert np.allclose(total,between+within,rtol=5.e-11,atol=1.e-12)
                            for i in range(2,39):
                                details.append(dict(**meta,kb=25*i,pairs=int(n[i]),measured_log_mean=ref[i],
                                     predicted_log_mean=bias[i]+ref[i],mean_log_error=bias[i],mse=total[i]/n[i],
                                     distance_mse=between[i]/n[i],within_mse=within[i]/n[i]))
                            all_rows.append(dict(**meta,pairs=len(dist),mean_log_error=residual.mean(),mse=np.mean(residual**2),
                                            distance_mse=between.sum()/len(dist),within_mse=within.sum()/len(dist)))
    rows=pd.DataFrame(all_rows)
    assert len(rows)==264 and len(details)==264*37
    rows.to_csv(where/'by_map.csv',index=False)
    pd.DataFrame(details).to_csv(where/'by_distance.csv',index=False)
    main=rows.groupby(['study','model'])[['mean_log_error','mse','distance_mse','within_mse']].mean()
    main.to_csv(where/'mean_errors.csv')
    out=[]
    for st in COHORTS:
        for first,second in [('PairTotal','Profiled'),('Poisson','BlockShape'),('Margins','BinShare'),('BlockTotal','Off')]:
            dif=main.loc[(st,first)]-main.loc[(st,second)]
            assert abs(dif.distance_mse+dif.within_mse-dif.mse)<1.e-11
            out.append(dict(study=st,first=first,second=second,mse_change=dif.mse,distance_change=dif.distance_mse,
                        within_change=dif.within_mse))
    vals=pd.DataFrame(out)
    vals.to_csv(where/'total_changes.csv',index=False)
    print(vals.to_string(index=False))
    keys=['study','chrom','seed','model']
    ref=pd.concat([pd.read_csv(p/'metrics.csv') for p in [ROOT/'all_results',other/'nested_results']])
    test=rows.merge(ref.query('kb==250')[keys+['matrix_mse']],on=keys,validate='one_to_one')
    assert len(test)==264
    discrepancy=abs(test.matrix_mse-test.mse).max()
    print('Maximum MSE difference from the score table',discrepancy)
    assert discrepancy<(1.e-11 if source else 1.e-7)
    if source is None:
        differences={}
        for stem,keys in [('by_map',['study','chrom','model','seed']),('by_distance',['study','chrom','model','seed','kb']),
                              ('mean_errors',['study','model']),('total_changes',['study','first','second'])]:
            def read(folder):return pd.read_csv(folder/(stem+'.csv')).set_index(keys).sort_index()
            q=read(where);orig=read(ROOT/'summaries/intensity')
            assert q.index.equals(orig.index) and q.columns.equals(orig.columns)
            delta=(q-orig).abs().max()
            differences[stem]=delta.to_dict()
            assert delta.max()<1.e-6,delta
        write(where/'cpu_error.json',differences)
        print('Compared all four intensity tables with the supplied results.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--locked',type=Path,help='Location of existing saved maps. The default recovers predictions on CPU.')
    p.add_argument('--nested',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'computed/intensity')
    a=p.parse_args()
    build(a.out,a.locked,a.nested)

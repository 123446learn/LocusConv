"""CPU verification from archived H9 coefficients through to held-chromosome scores."""
from pathlib import Path
import os,sys,hashlib,json,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from metrics import structural,blockprofiles
TOP=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('CONTACT_STUDY',TOP)).resolve()
W=TOP/'work' if (TOP/'work/context').exists() else ROOT/'summaries'
CPU=W/'adapt_cpu' if (W/'adapt_cpu').exists() else ROOT/'adapt_cpu'
sys.path.insert(0,str(CPU))
import replay_adapter as ra
import replay_factor as rf
CH=['chr3','chr5','chr7','chr9','chr21']
DIMS=['f1','precision','recall','tp','truth','calls','budget_tp','budget_calls','shape','response_spearman','response_rmse','response_top20']
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def verify():
    d=json.loads((CPU/'ALL_SHA256.json').read_text(encoding='utf8'))
    for k,h in d.items():
        assert Path(k).name==k and sha(CPU/k)==h
    print('Verified H9 input and coefficient files',len(d),flush=True)
def assess(c,panels,extra,save,processed=False):
    assert c in CH
    path=save/(c+'.csv')
    ref=ROOT/'evaluation'
    f=ref/('H9_'+c+'.npz')
    assert sha(f)==json.loads((ref/'RECORD.json').read_text(encoding='utf8'))['files'][f.name]
    z=rf.inputs(CPU,c,processed)
    ij=z['pp'].astype('int64');ok=z['valid'].astype(bool);bs=z['blocks']
    with np.load(f) as raw:
        assert np.array_equal(raw['pp'],ij)
        y=raw['Y']
    def profiles(u):
        arrays,bad=blockprofiles(ij,ok,bs,u)
        assert not bad
        return arrays
    Y=profiles(y);N=profiles(z['N']);rows=[]
    def measure(p,m,sd,v):
        q=profiles(v)
        for w in [10,20]:
            valid=ok&np.isfinite(N[w])&np.isfinite(Y[w])
            assert np.isfinite(q[w][valid]).all()
            t=structural(q[w],Y[w],N[w],valid)
            t['budget_tp']=round(t['fixed_budget_boundary_recall']*t['truth'])
            rows.append(dict(panel=p,model=m,seed=sd,chrom=c,kb=w*25,**{k:t[k] for k in DIMS}))
    for m in ['Normal','Template']:measure('Z',m,'fixed',z['N' if m=='Normal' else m])
    coefficients={}
    for suffix in ['_coefficients.npz','_factor.npz']:
        with np.load(CPU/(c+suffix)) as r:
            assert not set(r.files)&set(coefficients)
            coefficients.update(dict(r))
    methods=['Spatial','Neighbors']+(list(rf.CELLS) if extra else ['LinearLocal'])
    for sd in ra.SEEDS:
        for m in ['Mixed','Linear','Count','Self','Rebuilt']:measure('Z',m,sd,z[m+'_'+sd])
        features=ra.all_features(z,sd)
        for m in methods:
            u,h=(rf.matrix(z,sd,features,m) if m in rf.CELLS else ra.feature_matrix(z,sd,features,m))
            for p in panels:
                theta=coefficients[p+'_'+m+'_'+sd]
                pred=u*np.exp(np.clip(h@theta,-4,4))
                assert np.isfinite(pred).all() and pred.min()>0
                measure(p,m,sd,pred)
            del h
        pd.DataFrame(rows).to_csv(path.with_suffix('.partial.csv'),index=False)
        print('H9',c,sd,len(rows),'scores',flush=True)
    v=pd.DataFrame(rows)
    assert len(v)==2*(2+3*(5+len(methods)*len(panels)))
    v.to_csv(path,index=False)
    return str(path)
def compare(save,paths):
    ref=pd.concat([pd.read_csv(W/'context'/(q+'.csv')) for q in ['adapt_metrics','factorial_metrics']])
    key=['chrom','panel','model','seed','kb']
    ref=ref[key+DIMS].drop_duplicates(key).set_index(key)
    u=pd.concat([pd.read_csv(f) for f in paths]).set_index(key)
    assert u.index.is_unique
    delta=(u-ref.loc[u.index]).abs()
    delta.to_csv(save/'absolute_differences.csv')
    tab=u.reset_index()
    tab['budget']=tab.panel.str[0].map({'P':'10 Mb','Q':'40 Mb','A':'All','Z':'Zero'})
    tab.groupby(['budget','model','kb'])[DIMS].mean().to_csv(save/'verified_means.csv')
    stats={'evaluations':len(u),'models':int(u.index.get_level_values('model').nunique()),
           'peak_absolute_difference':delta.max().to_dict(),'differences_above_1e_6':(delta>1e-6).sum().to_dict(),
           'missing_mismatch':(u.isna()!=ref.loc[u.index].isna()).sum().to_dict()}
    (save/'summary.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print('Absolute differences',stats,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'computed/h9_validation')
    p.add_argument('--chrom',nargs='+',choices=CH,default=['chr21'])
    p.add_argument('--panels',nargs='+',choices=ra.PANELS,default=['P00'])
    p.add_argument('--factorial',action='store_true')
    p.add_argument('--all',action='store_true',help='Score all five H9 chromosomes and all 4320 adapter fits')
    p.add_argument('--from-normal',action='store_true',help='Also recompute upstream H9 predictors from processed features')
    p.add_argument('--workers',type=int,default=1,choices=range(1,6))
    a=p.parse_args();verify()
    if a.all:a.chrom=CH;a.panels=ra.PANELS;a.factorial=True
    a.out.mkdir(exist_ok=True,parents=True)
    result=[]
    if a.workers>1:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            jobs=[pool.submit(assess,c,a.panels,a.factorial,a.out,a.from_normal) for c in a.chrom]
            for job in as_completed(jobs):result.append(job.result())
    else:
        for c in a.chrom:result.append(assess(c,a.panels,a.factorial,a.out,a.from_normal))
    compare(a.out,result)

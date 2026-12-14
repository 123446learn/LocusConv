"""Investigate any rank-sensitive H9 scores using both saved and recomputed normal predictions."""
from h9_check import *
from metrics import calls,winok,contrast,rho
from scipy.stats import rankdata
def run(path,out):
    delta=pd.read_csv(path/'absolute_differences.csv')
    flag=delta.loc[delta.response_spearman>1.e-6]
    ref=pd.concat([pd.read_csv(W/'context'/(q+'.csv')) for q in ['adapt_metrics','factorial_metrics']])
    replays=[]
    for c,items in flag.groupby('chrom'):
        f=ROOT/'evaluation'/('H9_'+c+'.npz')
        assert sha(f)==json.loads((f.parent/'RECORD.json').read_text(encoding='utf8'))['files'][f.name]
        with np.load(f) as y:target=y['Y']
        z1=rf.inputs(CPU,c,False);z2=rf.inputs(CPU,c,True)
        ij=z1['pp'].astype('int64');ok=z1['valid'].astype(bool);bs=z1['blocks']
        def iso(x):
            wmap,bad=blockprofiles(ij,ok,bs,x)
            assert not bad
            return wmap
        Y=iso(target);N=iso(z1['N'])
        for item in items.itertuples(index=False):
            m=item.model;sd=item.seed;p=item.panel;w=item.kb//25
            k=p+'_'+m+'_'+sd
            for suf in ['_coefficients.npz','_factor.npz']:
                with np.load(CPU/(c+suf)) as d:
                    if k in d:theta=d[k];break
            else:raise ValueError(k)
            valid=ok&np.isfinite(Y[w])&np.isfinite(N[w])
            cand=winok(sorted(calls(N[w],valid)),valid)
            actual=contrast(Y[w],cand)-contrast(N[w],cand)
            def score(z):
                base,F=rf.matrix(z,sd,ra.all_features(z,sd),m)
                q=base*np.exp(np.clip(F@theta,-4,4))
                prof=iso(q)[w]
                return contrast(prof,cand)-contrast(N[w],cand)
            a=score(z1);b=score(z2)
            with np.load(W/'h9_verified'/'rank_cases.npz') as cases:
                saved=cases[c+'_'+k].astype('d')
            original=contrast(iso(saved)[w],cand)-contrast(N[w],cand)
            ranks=rankdata(original);new=rankdata(b)
            ref0=ref[(ref.panel==p)&(ref.model==m)&(ref.kb==w*25)&(ref.seed==sd)&(ref.chrom==c)]
            old=ref0.response_spearman.to_numpy()
            assert len(old) and np.ptp(old)<1.e-10 and abs(rho(original,actual)-old[0])<1.e-10
            row=dict(chrom=c,model=m,panel=p,seed=sd,kb=w*25,count=len(a),original=old[0],cached=rho(a,actual),
                     from_normal=rho(b,actual),changed_ranks=int(np.sum(ranks!=new)),max_rank_shift=float(abs(ranks-new).max()),
                     max_response_difference=float(abs(original-b).max()),
                     max_original_gap_among_changed=float(np.ptp(original[new!=ranks])) if (new!=ranks).any() else 0.0)
            print(row,flush=True)
            replays.append(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(replays).to_csv(out,index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=W/'h9_verified')
    p.add_argument('--out',type=Path,default=ROOT/'computed/h9_rank_check.csv')
    a=p.parse_args();verify();run(a.input,a.out)

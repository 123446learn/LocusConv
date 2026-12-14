"""Summary of every arm plus the paired 2 x 2 Poisson contrast."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import analyse as a
from all_effects import M,extra
P=['Profiled','Margins','Recombined']
E=[(m,ref) for m in P for ref in ['Off','Full']]+[('Poisson',m) for m in P]+[
    ('Profiled','Margins'),('Profiled','Pair'),('Margins','End'),('Recombined','Profiled'),('Recombined','Margins')]
def interaction(path,out,B):
    v=a.by_seed(pd.read_csv(path/'blocks.csv'))
    terms=[('Poisson',1.),('Profiled',-1.),('Margins',-1.),('Off',1.)]
    stats=[]
    for (st,kb),d in v.groupby(['study','kb']):
        for ng in [4,1]:
            seed=261213+ng*100+(st=='H9')
            vals,_=a.boot(d,ng,np.random.default_rng(seed),B)
            eff=sum(coef*vals[:,a.MAIN.index(arm)] for arm,coef in terms)
            for i,m in enumerate(['f1','fixed_budget_boundary_recall','budget_f1']):
                y=eff[1:,i];lo,hi=np.nanquantile(y,[.025,.975])
                stats.append(dict(study=st,kb=kb,Mb=ng*2.5,metric=m,delta=eff[0,i],lo=lo,hi=hi,n_valid=np.isfinite(y).sum(),n_draws=B,rng=seed))
    pd.DataFrame(stats).to_csv(out/'interaction.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=a.ROOT/'all_results')
    p.add_argument('--out',type=Path,default=a.ROOT/'summaries')
    p.add_argument('--draws',type=int,default=10000)
    args=p.parse_args()
    a.MAIN.extend(M+P)
    a.C.extend(extra+E)
    assert len(set(a.C))==len(a.C)
    a.run(args.in_dir,args.out,args.draws)
    interaction(args.in_dir,args.out,args.draws)

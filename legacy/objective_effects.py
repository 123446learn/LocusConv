"""Add loss controls to the original tables. The original results remain unchanged."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
import analyse as a
from all_effects import M,extra
from final_effects import P,E,interaction
from combine import J,sha
F=['PoisQ','UnitRaw','UnitWeight']
H=[(v,'Off') for v in F]+[(s,v) for v in F for s in ['Profiled','Poisson']]+[('UnitWeight','UnitRaw')]
def run(base,extra_dir,tables,out,n):
    for p in [base,extra_dir]:
        for key,row in J(p/'RESULTS.json')['tables'].items():assert sha(p/key)==row['sha256'],(key,p)
    tables.mkdir(parents=True,exist_ok=True)
    for key in ['metrics.csv','blocks.csv','errors.csv','events.csv.gz']:
        x,y=[pd.read_csv(p/key,float_precision='round_trip') for p in [base,extra_dir]]
        assert set(y.model)==set(F)
        z=pd.concat([x,y],ignore_index=True)
        if key=='metrics.csv':
            cc=['truth','budget','n_pairs','blocks','n_shape','n_response']
            assert (z.groupby(['study','chrom','kb'])[cc].nunique()==1).all().all()
        z.to_csv(tables/key,index=False,compression={'method':'gzip','mtime':0} if key.endswith('gz') else None)
    a.MAIN.extend(M+P+F)
    a.C.extend(extra+E+H)
    assert len(set(a.C))==len(a.C)
    a.run(tables,out,n)
    interaction(tables,out,n)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=a.ROOT/'all_results')
    p.add_argument('--extra',type=Path,default=a.ROOT/'objective_results')
    p.add_argument('--tables',type=Path,default=a.ROOT/'derived'/'combined')
    p.add_argument('--out',type=Path,default=a.ROOT/'derived'/'objectives')
    p.add_argument('--draws',type=int,default=10000)
    q=p.parse_args();run(q.base,q.extra,q.tables,q.out,q.draws)

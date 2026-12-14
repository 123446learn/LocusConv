"""Rebuild uncertainty and score summaries from the fixed chromosome and block tables."""
import os, sys, argparse, subprocess, json
from pathlib import Path
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[x]='1'
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.environ['CONTACT_STUDY']=str(ROOT)
def compare(a,b):
    x=pd.read_csv(a);y=pd.read_csv(b)
    if bool(set(x.columns)^set(y.columns)) or x.shape!=y.shape:raise ValueError(str(a))
    y=y[x.columns]
    # Floating-point parsing and bootstrapping may vary at machine precision.
    pd.testing.assert_frame_equal(x,y,check_exact=False,check_dtype=False,atol=1.e-11,rtol=1.e-10)
    return [len(y),len(y.columns)]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'computed/analysis')
    where=parser.parse_args().out.resolve()
    if not where.is_relative_to(ROOT/'computed'):raise ValueError('Choose an output directory under computed/.')
    where.mkdir(parents=True,exist_ok=True)
    success={}
    for tool,folder,extra in [('final_effects','final',[]),('objective_effects','objectives',['--tables',where/'joined']),
                          ('robustness','robustness',[]),('components','components',[]),('check_terms','term_support',[])]:
        print('Recalculating',folder,flush=True)
        out=where/folder
        subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/(tool+'.py')),'--out',str(out),*map(str,extra)],check=True)
        ref=ROOT/'summaries'/folder
        for p in sorted(ref.glob('*.csv')):
            success[folder+'/'+p.name]=compare(p,out/p.name)
        (where/'checks.json').write_text(json.dumps(success,indent=2)+'\n')
        print('Verified',len(success),'tables',flush=True)
if __name__=='__main__':main()

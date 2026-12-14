"""Compare the local ordering and separate-library checks with the full CPU replay."""
from pathlib import Path
import os,sys,subprocess,json,argparse
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--replay',type=Path,default=ROOT/'computed/complete_cpu')
    args=p.parse_args();work=args.replay.resolve()
    if not (work/'comparison.json').is_file():raise FileNotFoundError('First run python code/recover.py --full')
    os.environ['CONTACT_STUDY']=str(work)
    out=work/'local_checks'
    for f in ['local_checks','state_check']:
        subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/(f+'.py'))],check=True)
    audit={}
    for name in ['summary','effects','library_summary','library_effects','library_chromosomes','replicates','by_block_summary']:
        x=pd.read_csv(ROOT/'summaries/local_checks'/(name+'.csv'))
        y=pd.read_csv(out/(name+'.csv'))
        assert x.shape==y.shape and list(x)==list(y)
        assert (x.isna()==y.isna()).all().all()
        fields=x.select_dtypes(include='number').columns
        for k in set(x.columns)-set(fields):assert x[k].equals(y[k]),(name,k)
        d=(x[fields]-y[fields]).abs()
        audit[name]=dict(rows=len(x),max_abs=float(d.max().max()),changed_above_1e_6=int((d>1e-6).sum().sum()))
    (out/'differences.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)

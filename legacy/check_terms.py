"""Apply the unchanged, retrospective four-library check to the scalar decomposition too."""
from pathlib import Path
import argparse
import pandas as pd
import libraries as lib
import positions as pos
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=lib.ROOT/'all_results')
    p.add_argument('--out',type=Path,default=lib.ROOT/'term_support')
    a=p.parse_args();s=a.out
    s.mkdir(parents=True,exist_ok=True)
    lib.METHODS.extend(['Profiled','Margins','Recombined'])
    lib.CONTRAST.extend([('Profiled','Margins'),('Profiled','Linear'),('Profiled','Off'),('Profiled','Poisson'),('Margins','Off')])
    z=lib.sites(a.in_dir,s)
    detail=lib.evaluate(z,a.in_dir,s);lib.bootstrap(detail,s)
    d=pd.read_csv(a.in_dir/'events.csv.gz')
    pos.check(s,d,s);pos.partition(d,s)

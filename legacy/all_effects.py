"""Recompute the same estimands for the full set of locked experiments."""
from pathlib import Path
import argparse
import analyse as a
M=['Window','Hidden','WindowNorm','HiddenNorm','ShamWindow','ShamHidden']
extra=[(m,ref) for m in M for ref in ['Off','Pair','Full']]+[
    ('Hidden','Window'),('HiddenNorm','WindowNorm'),('ShamHidden','ShamWindow'),
    ('HiddenNorm','ShamHidden'),('WindowNorm','ShamWindow'),('HiddenNorm','Hidden'),('WindowNorm','Window')]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--in-dir',type=Path,default=a.ROOT/'combined')
    p.add_argument('--out',type=Path,default=a.ROOT/'summaries')
    p.add_argument('--draws',type=int,default=10000)
    args=p.parse_args()
    a.MAIN.extend(M)
    a.C.extend(extra)
    a.run(args.in_dir,args.out,args.draws)

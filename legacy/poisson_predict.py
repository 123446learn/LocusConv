"""Apply the three Poisson objectives on the same roster as the main study."""
from pathlib import Path
import argparse
import torch
from study import ROOT,COHORTS
from poisson_fit import ARMS
from infer import predict
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',nargs='+',choices=COHORTS,default=list(COHORTS))
    p.add_argument('--chrom')
    p.add_argument('--arm',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',type=Path,default=ROOT/'poisson_predictions')
    p.add_argument('--weights',type=Path,default=ROOT/'poisson_weights')
    a=p.parse_args()
    predict(a.study,a.chrom,a.arm,a.weights,a.out,a.device)

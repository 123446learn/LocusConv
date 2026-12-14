"""Recover the four additional arms on CPU, then check scores and individual calls."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from study import ROOT,COHORTS,HERE,J,sha,write
from nested_fit import ARMS
from infer import predict
import evaluate

def compare(weights,reference,out):
    weights=weights.resolve()
    reference=reference.resolve()
    out=out.resolve()
    assert not out.is_relative_to(reference) and not out.is_relative_to(weights)
    out.mkdir(parents=True,exist_ok=True)
    pred=out/'predictions'
    res=out/'results'
    info=J(weights/'WEIGHTS.json')
    assert len(info)==36 and all(sha(weights/key)==h for key,h in info.items())
    if not (pred/'LOCK.json').is_file():
        predict(list(COHORTS),None,ARMS,weights,pred,'cpu')
    lock=J(pred/'LOCK.json')
    assert lock['models']==ARMS and lock['device']=='cpu' and lock['studies']==list(COHORTS)
    assert lock['weights']==info and len(lock['predictions'])==11
    assert all(sha(HERE/n)==h for n,h in lock['code'].items())
    assert all(sha(pred/n)==h for n,h in lock['predictions'].items())
    assert all(sha(ROOT/'data'/'inputs'/n)==h for n,h in lock['inputs'].items())
    if not (res/'RESULTS.json').is_file():
        evaluate.run(pred,res,extras=False)
    assert J(res/'RESULTS.json')['prediction_lock']==sha(pred/'LOCK.json')
    for d in (res,reference):
        record=J(d/'RESULTS.json')
        for file,h in record['tables'].items():assert sha(d/file)==h['sha256']
    keys=['study','chrom','model','seed','kb']
    def read(d,file):
        return pd.read_csv(d/file)
    def frame(d,file,ids):
        tbl=read(d,file)
        assert not tbl.duplicated(ids).any()
        return tbl.set_index(ids).sort_index()
    calls=[frame(d,'events.csv.gz',keys+['bin25']) for d in (reference,res)]
    match=calls[0].equals(calls[1])
    if not match:
        pd.concat(calls).reset_index().drop_duplicates(keep=False).to_csv(out/'nested_call_changes.csv',index=False)
    a,b=[frame(d,'metrics.csv',keys) for d in (reference,res)]
    assert a.index.equals(b.index) and set(a)==set(b) and len(b)==352
    b=b[a.columns]
    delta=(a-b).abs()
    delta.to_csv(out/'nested_absolute_difference.csv')
    check=['tp','truth','calls','budget_calls','budget_tp']
    data=dict(n_weights=len(info),n_scores=len(b),n_fields=len(b.columns),
              n_events=len(calls[1]),exact_event_match=match,
              rows_with_changed_counts=int(delta[check].ne(0).any(axis=1).sum()),
              missing_mismatch=int((a.isna()!=b.isna()).sum().sum()),
              full_differences={k:float(v) if np.isfinite(v) else None for k,v in delta.max().items()},
              fields_above_1e_6={k:int(v) for k,v in (delta>1.e-6).sum().items() if v>0})
    write(out/'nested_cpu_comparison.json',data)
    print('Scores',data['n_scores'],'event records',data['n_events'],'identical events',match,
          'fields with changes above 1e-6',data['fields_above_1e_6'],flush=True)
    if not match or data['missing_mismatch'] or data['rows_with_changed_counts']:
        raise RuntimeError('Inspect nested_cpu_comparison.json and the row-level comparisons.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=ROOT/'nested_weights')
    p.add_argument('--reference',type=Path,default=ROOT/'nested_results')
    p.add_argument('--out',type=Path,default=ROOT/'computed/nested_cpu')
    a=p.parse_args()
    compare(a.weights,a.reference,a.out)

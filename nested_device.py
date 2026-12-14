"""Replay the four additional factorial arms with the original code in an extracted offline archive."""
import argparse,json,sys,os,time,platform
from pathlib import Path
from datetime import datetime,timezone
def main(root,device):
    root=root.resolve(strict=True)
    os.environ['CONTACT_STUDY']=str(root)
    sys.path.insert(0,str(root/'code'))
    import hashlib
    def h(f):
        with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
    assert h(root/'SHA256.json')=='7bc2873e5b5a73c9d24a4b77f9a0470fb649cfc5272c06e13db4c422804e07e4'
    assert all(h(root/k)==v for k,v in json.loads((root/'SHA256.json').read_bytes()).items() if k.startswith('code/'))
    import numpy as np, pandas as pd, torch
    from study import COHORTS,HERE,J,sha,write
    from nested_fit import ARMS
    from infer import predict
    import evaluate
    assert HERE==root/'code'
    weights=root/'nested_weights';reference=root/'nested_results'
    out=root/'computed'/('nested_device_'+device)
    out.mkdir(exist_ok=True,parents=True)
    pred=out/'predictions';res=out/'results'
    start=time.monotonic()
    record={'started':datetime.now(timezone.utc).isoformat(),'device':device,'os':platform.platform(),
      'python':platform.python_version(),'torch':str(torch.__version__),'device_name':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}
    info=J(weights/'WEIGHTS.json')
    assert len(info)==36 and all(sha(weights/key)==v for key,v in info.items())
    if not (pred/'LOCK.json').is_file():
        predict(list(COHORTS),None,ARMS,weights,pred,device)
    lock=J(pred/'LOCK.json')
    assert lock['models']==ARMS and lock['device']==device and lock['studies']==list(COHORTS)
    assert lock['weights']==info and len(lock['predictions'])==11
    assert all(sha(HERE/n)==v for n,v in lock['code'].items())
    assert all(sha(pred/n)==v for n,v in lock['predictions'].items())
    assert all(sha(root/'data'/'inputs'/n)==v for n,v in lock['inputs'].items())
    if not (res/'RESULTS.json').is_file():evaluate.run(pred,res,extras=False)
    assert J(res/'RESULTS.json')['prediction_lock']==sha(pred/'LOCK.json')
    for loc in (res,reference):
        for fn,r in J(loc/'RESULTS.json')['tables'].items():assert sha(loc/fn)==r['sha256']
    keys=['study','chrom','model','seed','kb']
    def frame(d,file,ids):
        tbl=pd.read_csv(d/file,float_precision='round_trip')
        assert not tbl.duplicated(ids).any()
        return tbl.set_index(ids).sort_index()
    events=[frame(d,'events.csv.gz',keys+['bin25']) for d in (reference,res)]
    match=events[0].equals(events[1])
    if not match:pd.concat(events).reset_index().drop_duplicates(keep=False).to_csv(out/'nested_call_changes.csv',index=False)
    a,b=[frame(d,'metrics.csv',keys) for d in (reference,res)]
    assert a.index.equals(b.index) and set(a)==set(b) and len(b)==352
    b=b[a.columns]
    delta=(a-b).abs()
    delta.to_csv(out/'nested_absolute_difference.csv')
    counts=['tp','truth','calls','budget_calls','budget_tp']
    record.update(n_weights=len(info),n_scores=len(b),n_fields=len(b.columns),
        n_events=len(events[1]),exact_event_match=match,
        rows_with_changed_counts=int(delta[counts].ne(0).any(axis=1).sum()),missing_mismatch=int((a.isna()!=b.isna()).sum().sum()),
        full_differences={k:float(v) if np.isfinite(v) else None for k,v in delta.max().items()},
        fields_above_1e_6={k:int(v) for k,v in (delta>1.e-6).sum().items() if v>0},
        finish=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start)
    write(out/'comparison.json',record)
    print('Scores',record['n_scores'],'events',record['n_events'],'identical',match,'fields above 1e-6',record['fields_above_1e_6'])
    if not match or record['missing_mismatch'] or record['rows_with_changed_counts']:
        raise RuntimeError('Inspect the device comparison and event change files.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Python assertions must be enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a=p.parse_args()
    main(a.root,a.device)

"""Recalculate predictions, then compare chromosome scores with the archive."""
import os,sys,json,shutil,argparse,hashlib
from pathlib import Path
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
HERE=Path(__file__).resolve().parent
SRC=HERE.parent
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def recover():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--full',action='store_true',help='Evaluate all Local32 arms on both studies, including pooling controls')
    p.add_argument('--out',type=Path,help='Use a dedicated folder under computed/. Locked steps can be resumed.')
    a=p.parse_args()
    mode='complete' if a.full else 'demo'
    dst=(a.out or SRC/'computed'/(mode+'_'+a.device)).resolve()
    if not dst.is_relative_to((SRC/'computed').resolve()):raise ValueError('Select a folder under computed/.')
    idx=json.loads((SRC/'SHA256.json').read_text(encoding='utf-8'))
    flag=dst/'replay.json'
    rec=dict(mode=mode,device=a.device,inputs=idx['INPUTS.json'])
    if flag.is_file():assert rec==json.loads(flag.read_text())
    else:
        dst.mkdir(exist_ok=False,parents=True)
        flag.write_text(json.dumps(rec))
    # This copy makes the test independent of the archived outputs and avoids symbolic links.
    for k,h in idx.items():
        if not (k=='INPUTS.json' or k.startswith(('data/','normal/','evaluation/','weights/')) or
                a.full and k.startswith(('poisson_weights/','profile_weights/','objective_weights/'))):continue
        f=dst/k
        if not f.exists():
            f.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(SRC/k,f)
        assert sha(f)==h,k
    os.environ['CONTACT_STUDY']=str(dst)
    import pandas as pd
    import study,infer,pool,profile_fit,poisson_fit,objective_fit,evaluate,combine
    assert study.ROOT==dst
    jobs=[('',infer.NAMES if a.full else ['Full'])]
    if a.full:jobs.extend([('profile_',profile_fit.ARMS),('poisson_',poisson_fit.ARMS),('objective_',objective_fit.ARMS),
                           ('pool_',[s+n for s in ('Geo','Pre') for n in pool.POOL])])
    for prefix,methods in jobs:
        print('Predicting',methods,flush=True)
        path=dst/(prefix+'predictions')
        if not (path/'LOCK.json').exists():
            if prefix=='pool_':pool.run(path,a.device)
            else:infer.predict(list(study.COHORTS) if a.full else ['RPE'],None if a.full else 'chr22',methods,
                               dst/(prefix+'weights'),path,a.device)
        lock=study.J(path/'LOCK.json')
        assert lock['device']==a.device and set(lock['models'])==set(methods)
        assert len(lock['predictions'])==(11 if a.full else 1)
        for nm,h in lock['predictions'].items():assert sha(path/nm)==h
        for nm,h in lock['code'].items():assert sha(HERE/nm)==h
    for prefix,_ in jobs:
        pred=dst/(prefix+'predictions');out=dst/(prefix+'results')
        if not (out/'RESULTS.json').exists():evaluate.run(pred,out,extras=(prefix==''))
        record=study.J(out/'RESULTS.json')
        assert sha(pred/'LOCK.json')==record['prediction_lock']
        for nm,h in record['tables'].items():assert sha(out/nm)==h['sha256']
    pairs=[('all_results','results')]
    if a.full:
        combine.run(dst/'results',dst/'profile_results',dst/'combined')
        combine.run(dst/'combined',dst/'poisson_results',dst/'all_results')
        pairs=[(x,x) for x in ['all_results','objective_results','pool_results']]
    keys=['study','chrom','kb','model','seed']
    exact=['tp','truth','calls','budget_calls','budget_tp']
    fields=exact+['precision','recall','f1','fixed_budget_boundary_recall','shape','response_rmse',
                  'response_spearman','response_top20','distance_pcc','matrix_rmse']
    logs={}
    for name,out in pairs:
        def read(folder):return pd.read_csv(folder/'metrics.csv').set_index(keys)[fields].sort_index()
        x=read(SRC/name);y=read(dst/out)
        if a.full:assert x.index.equals(y.index)
        x=x.loc[y.index]
        delta=(x-y).abs()
        delta.to_csv(dst/(name+'_absolute_difference.csv'))
        summary=dict(scores=len(y),rows_with_changed_counts=int(delta[exact].ne(0).any(axis=1).sum()),
                     mismatched_na=int((x.isna()!=y.isna()).to_numpy().sum()),max_absolute_difference=delta.max().to_dict(),
                     changes_above_1e_6=(delta>1.e-6).sum().to_dict())
        print(name,json.dumps(summary),flush=True)
        logs[name]=summary
    study.write(dst/'comparison.json',logs)
    if any(s['rows_with_changed_counts'] or s['mismatched_na'] for s in logs.values()):
        print('Inspect comparison.json and the row-level differences for device-dependent decisions.')
if __name__=='__main__':recover()

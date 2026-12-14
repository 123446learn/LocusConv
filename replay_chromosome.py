"""Recompute every Local32 arm for a selected chromosome. Requires the private offline inputs."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,os,sys,hashlib,json,time,shutil,gc,platform
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,obj):p.write_bytes((json.dumps(obj,allow_nan=False,sort_keys=True,indent=2)+'\n').encode())
def selected(name):
    st,c=name.split('_')
    if c not in {'RPE':{'chr1','chr22','chr21','chr17','chr12','chr15'},'H9':{'chr3','chr5','chr7','chr9','chr21'}}[st]:
        raise ValueError('Choose a chromosome in the archived evaluation.')
    return st,c
def source_files(name):
    selected(name)
    return ['INPUTS.json','data/inputs/'+name+'.npz','evaluation/'+name+'.npz','evaluation/RECORD.json',
            'normal/'+name+'.npz','normal/coeff.npz','normal/NORMAL.json']+[f'data/fold{k}/context.npz' for k in (1,2,3)]+[
        folder+'/'+file for folder in ('all_results','pool_results','objective_results','nested_results') for file in ('metrics.csv','events.csv.gz')]
def required(src,name):
    assert sha(src/'SHA256.json')=='7bc2873e5b5a73c9d24a4b77f9a0470fb649cfc5272c06e13db4c422804e07e4'
    manifest=read(src/'SHA256.json')
    directories=['code','weights','poisson_weights','profile_weights','objective_weights','nested_weights']
    return {n:manifest[n] for n in source_files(name)+[k for k in manifest if k.split('/')[0] in directories]}
def audit(loc,ref,st,c,group):
    import numpy as np,pandas as pd
    keys=['study','chrom','model','seed','kb']
    def data(d,f,idx):
        q=pd.read_csv(d/f)
        if d==ref:q=q.loc[(q.study==st)&(q.chrom==c)]
        if q.empty or q.duplicated(idx).any():raise AssertionError('Empty or repeated keys.')
        return q.set_index(idx).sort_index()
    obs,calc=[data(d,'events.csv.gz',keys+['bin25']) for d in (ref,loc)]
    match=obs.equals(calc)
    a,b=[data(d,'metrics.csv',keys) for d in (ref,loc)]
    if not a.index.equals(b.index) or set(a)!=set(b) or len(a.columns)!=41:raise AssertionError(group)
    b=b[a.columns]
    diff=(a-b).abs()
    diff.to_csv(loc/'abs_error.csv')
    stats=dict(scores=len(a),events=len(obs),event_equal=match,missing_mismatch=int((a.isna()!=b.isna()).to_numpy().sum()),
       changed_counts=int((diff[['tp','truth','calls','budget_calls','budget_tp']]!=0).any(axis=1).sum()),
       max_abs={n:float(x) for n,x in diff.max().items() if np.isfinite(x) and x>0},
       above_1e_6={n:int(x) for n,x in (diff>1.e-6).sum().items() if x>0})
    return stats
def main(src,out,name,device):
    start=time.monotonic()
    def note(*items):print('RUN',name,round(time.monotonic()-start,2),*items,flush=True)
    st,c=selected(name)
    refs=required(src,name)
    for n,v in refs.items():
        if sha(src/n)!=v:raise ValueError('Changed inputs: '+n)
    note('verified',len(refs))
    out.mkdir(exist_ok=False,parents=True)
    os.environ['CONTACT_STUDY']=str(src)
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(src/'code'))
    import numpy as np, pandas as pd, torch
    import study,infer,profile_fit,poisson_fit,objective_fit,nested_fit,pool,evaluate
    assert study.ROOT==src and c in study.COHORTS[st]
    # Only the current chromosome is evaluated. All scoring and inference functions are unchanged.
    study.COHORTS.clear();study.COHORTS[st]=[c]
    study.configure()
    rec={'start_utc':datetime.now(timezone.utc).isoformat(),'study':st,'chromosome':c,'device':device,
      'python':platform.python_version(),'machine':platform.machine(),'system':platform.system(),'release':platform.release(),
      'numpy':np.__version__,'pandas':pd.__version__,'torch':str(torch.__version__),'files_verified':len(refs),
      'verified_set':hashlib.sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest(),'groups':{}}
    jobs=[('',infer.NAMES),('profile_',profile_fit.ARMS),('poisson_',poisson_fit.ARMS),
          ('objective_',objective_fit.ARMS),('nested_',nested_fit.ARMS),('pool_',None)]
    # pool.run expects the raw predictions and the two relevant weight folders under its own root.
    # Other readers still resolve inputs against the immutable source location.
    for k in ('weights','poisson_weights'):shutil.copytree(src/k,out/k)
    shutil.copyfile(src/'INPUTS.json',out/'INPUTS.json')
    pool.ROOT=out
    combined={'metrics.csv':[],'events.csv.gz':[]}
    for prefix,names in jobs:
        p=out/(prefix+'predictions')
        if names is None:pool.run(p,device)
        else:infer.predict([st],c,names,src/(prefix+'weights'),p,device)
        lock=study.J(p/'LOCK.json')
        assert len(lock['predictions'])==1 and lock['device']==device
        assert all(sha(study.HERE/f)==v for f,v in lock['code'].items())
        note('predicted',prefix or 'original')
        d=out/(prefix+'results')
        evaluate.run(p,d,extras=(prefix==''))
        r=study.J(d/'RESULTS.json')
        assert r['prediction_lock']==sha(p/'LOCK.json')
        for f,v in r['tables'].items():assert sha(d/f)==v['sha256']
        if prefix in ('','profile_','poisson_'):
            for k in combined:combined[k].append(pd.read_csv(d/k,float_precision='round_trip'))
            if prefix!='poisson_':
                note('scored',prefix or 'original');gc.collect();continue
            d=out/'all_results';d.mkdir()
            for k in combined:pd.concat(combined[k],ignore_index=True).to_csv(d/k,index=False)
            combined.clear()
        metrics=audit(d,src/d.name,st,c,d.name)
        rec['groups'][d.name]=metrics
        note(d.name,'scores',metrics['scores'],'events',metrics['events'],'equal',metrics['event_equal'])
        write(out/'audit.json',rec)
        gc.collect()
    groups=list(rec['groups'].values())
    rec.update(n_scores=sum(d['scores'] for d in groups),n_events=sum(d['events'] for d in groups),
       elapsed_seconds=round(time.monotonic()-start,2),finished_utc=datetime.now(timezone.utc).isoformat())
    rec['exact_calls']=all(r['event_equal'] and r['missing_mismatch']==r['changed_counts']==0 for r in groups)
    rec['beyond_1e_4']=any(max(r['max_abs'].values(),default=0)>1.e-4 for r in groups)
    write(out/'audit.json',rec)
    print('CHROMOSOME '+json.dumps(rec,separators=(',',':'),allow_nan=False),flush=True)
    if rec['n_scores']!=332 or not rec['exact_calls'] or rec['beyond_1e_4']:raise RuntimeError('Review the saved numerical discrepancies.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions must be enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('chromosome',help='For example, RPE_chr22 or H9_chr21.')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=parser.parse_args()
    main(a.source.resolve(),a.output.resolve(),a.chromosome,a.device)

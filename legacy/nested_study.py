"""Train new controls in isolated folds, seal weights and predictions before evaluation."""
from pathlib import Path
import time,sys,subprocess,argparse
import numpy as np,pandas as pd,torch
from study import ROOT,HERE,sha,J,write,configure,DEV,COHORTS,FOLDS,SEEDS,statehash,fold
from model import model
from nested_fit import ARMS,FILES
from infer import predict

def seal(where):
    configure()
    wdir=where/'nested_weights'
    quantities=[];traces=[];inputs=[];hashes={}
    for k in FOLDS:
        wd=wdir/f'fold{k}'
        info=J(wd/'preflight.json')
        cal,ctx=fold(k)
        for f,h in info['sources'].items():assert sha(HERE/f)==h
        inputs.extend([dict(fold=k,**x) for x in info['measurements']])
        for sd in SEEDS:
            item=next(x for x in cal['reference'] if x['seed']==sd)
            for arm in ARMS:
                fn=wd/f'{arm}_s{sd}.pt'
                z=J(fn.with_suffix('.json'))
                assert z['sources']==info['sources']
                assert (z['k'],z['seed'],z['arm'],z['steps'])==(k,sd,arm,360)
                assert z['order']==item['schedule_sha256'] and z['initial_hash']==item['initial_hash']
                assert z['weights']==sha(fn) and z['weight_replay_max_error']==0
                assert z['max_error']<1.e-8 and len(z['grad_norm'])==13
                assert [v['step'] for v in z['trace']]==[0,120,240,360]
                assert {f'data/fold{k}/{c}_fit.npz' for c in DEV}<=set(z['opened'])
                assert all(x.startswith(('data/inputs/RPE_chr4.','data/inputs/RPE_chr11.',f'data/fold{k}/','INPUTS.json')) for x in z['opened'])
                net=model(sd);net.load_state_dict(torch.load(fn,weights_only=True,map_location='cpu'))
                assert statehash(net)==z['final_hash']
                hashes[fn.relative_to(wdir).as_posix()]=z['weights']
                quantities.append(dict(fold=k,model=arm,seed=sd,seconds=z['elapsed_seconds'],coefficient=z['coefs'][arm],
                         steps=z['steps'],gradient_samples=len(z['grad_norm']),max_norm=max(v[1] for v in z['grad_norm']),
                         max_error=z['max_error'],replay=z['weight_replay_max_error'],sha=z['weights']))
                traces.extend([dict(fold=k,model=arm,seed=sd,**v) for v in z['trace']])
    assert (len(quantities),len(traces),len(inputs))==(36,144,54)
    for rows,name in [(quantities,'fitting'),(traces,'trace'),(inputs,'preflight')]:
        pd.DataFrame(rows).to_csv(where/('nested_'+name+'.csv'),index=False)
    write(wdir/'WEIGHTS.json',hashes)
    return hashes

def main(where,device,run_training):
    where=where.resolve();where.mkdir(exist_ok=True,parents=True)
    post=['nested_study.py','evaluate.py','metrics.py','infer.py','linear.py']
    hashes={f:sha(HERE/f) for f in FILES+post}
    lock=where/'nested_protocol.json'
    if lock.is_file():assert J(lock)['code']==hashes
    else:write(lock,dict(code=hashes,models=ARMS,start=time.time(),input_set=sha(ROOT/'INPUTS.json')))
    def job(filename,*args):
        subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/filename),*map(str,args)],check=True)
    if run_training:
        for k in FOLDS:
            job('nested_fit.py','--fold',k,'--device',device,'--out',where/'nested_weights','--check')
        print('Validated all 54 fitting block appearances before optimization',flush=True)
        for k in FOLDS:
            job('nested_fit.py','--fold',k,'--device',device,'--out',where/'nested_weights')
    def check():
        for f,h in hashes.items():assert sha(HERE/f)==h
    check()
    w=seal(where);before=where/'nested_freeze.json'
    if before.exists():assert J(before)['weights']==w
    else:write(before,dict(stamp=time.time(),weights=w,code=hashes))
    pred=where/'nested_predictions';res=where/'nested_results'
    if not (pred/'LOCK.json').exists():
        predict(list(COHORTS),None,ARMS,where/'nested_weights',pred,device)
    z=J(pred/'LOCK.json')
    assert z['models']==ARMS and z['weights']==w and len(z['predictions'])==11
    for fn,h in z['predictions'].items():assert sha(pred/fn)==h
    check()
    if not (res/'RESULTS.json').exists():
        job('evaluate.py','--pred',pred,'--out',res,'--no-baselines')
    rec=J(res/'RESULTS.json')
    assert rec['prediction_lock']==sha(pred/'LOCK.json') and J(before)['stamp']<=z['time']<=rec['created']
    for n,o in rec['tables'].items():assert sha(res/n)==o['sha256']
    print('verified: all new controls',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--fit',action='store_true',help='Fit the four nested controls before evaluation')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args();main(a.out,a.device,a.fit)

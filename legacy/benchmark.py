"""Cost of exposing separate training objectives at a fixed parameter state. No optimization."""
import argparse,time,sys
from pathlib import Path
from statistics import median
import numpy as np
import torch
from model import model
from study import DEV,ROOT,configure,allow_one_fold,fold,fit_set,verified,write,statehash
from fit import terms
from poisson_fit import one,attach

def run(device,out):
    configure()
    out=out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    k=1
    log=allow_one_fold(k,out)
    cal,ctx=fold(k)
    tr=[fit_set(k,c,device,cal,ctx) for c in DEV]
    for node,blocks in tr:
        for t in blocks:attach(t,device)
    seq=np.load(verified('data/fold1/order_7.npy'))
    net=model(7).to(device).train()
    initial=statehash(net)
    assert initial==next(x for x in cal['reference'] if x['seed']==7)['initial_hash']
    arms=['Poisson','Profiled','Margins','Recombined']
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    def step(arm,order):
        net.zero_grad(set_to_none=True)
        y=[]
        for (n,ts),idx in zip(tr,order):
            t=ts[idx]
            fn=terms if arm=='Poisson' else one
            y.append(fn(net,n,t,arm,cal)[0])
        v=torch.stack(y).mean()
        v.backward()
        return v
    def timing(arm,batches):
        sync()
        start=time.perf_counter()
        for order in batches:
            v=step(arm,order)
        sync()
        ms=1000*(time.perf_counter()-start)/len(batches)
        assert torch.isfinite(v) and all(torch.isfinite(p.grad).all() for p in net.parameters())
        return ms
    for a in arms:timing(a,seq[:6])
    rng=np.random.default_rng(2747)
    rows=[]
    for i in range(12):
        b=seq[20*i:20*(i+1)]
        order=list(map(str,rng.permutation(arms)))
        ms={a:timing(a,b) for a in order}
        rows.append(dict(repeat=i+1,order=order,ms=ms))
    assert initial==statehash(net)
    averages={a:[round(float(x),5) for x in np.quantile([z['ms'][a] for z in rows],[.25,.50,.75])] for a in arms}
    ratio={a:median([z['ms'][a]/z['ms']['Poisson'] for z in rows]) for a in arms}
    result=dict(fold=k,seed=7,python=sys.version.split()[0],torch=str(torch.__version__),threads=torch.get_num_threads(),
                device=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',cuda=torch.version.cuda,
                batch_blocks=2,repeats=len(rows),steps_per_repeat=20,warmup=6,
                initial_hash=initial,parameter_updates=0,
                quartiles_ms=averages,median_relative_time=ratio,timings=rows,access=sorted(log))
    write(out/'benchmark.json',result)
    print(averages,ratio)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--out',type=Path,default=ROOT/'timings')
    a=p.parse_args()
    run(a.device,a.out)

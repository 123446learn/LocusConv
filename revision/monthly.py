"""Chronological count example with a fixed, one-coefficient prediction family.
Run --step fit, then --step forecast, then --step score, or --step all.
No current-month margin appears in forecasts. Evaluation projections are scores.
"""
import argparse,calendar,csv,hashlib,json
from pathlib import Path
import numpy as np
from count_graph import Design,rectangular,divergence
DESIGN=Design(rectangular(3,21))
METHODS=('independence','carry','poisson','pair')
EXPOSURES=('raw','calendar')
def month(src,t):
    return src/('month_%02d.csv'%t)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def record(p,d):p.write_bytes((json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8'))
def get(p):return json.loads(p.read_text(encoding='utf-8'))
def write_table(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def read(src,t):
    p=month(src,t)
    with p.open(encoding='utf-8') as f:
        h,*rows=list(csv.reader(f))
    assert len(h)==22 and h[0]=='origin' and h[-1]=='Other' and [r[0] for r in rows]==['EWR','JFK','LGA']
    x=np.array([r[1:] for r in rows],dtype=np.float64)
    assert x.shape==(3,21) and np.min(x)>=0 and np.all(x.sum(axis=0)>0) and np.all(x.sum(axis=1)>0)
    return x
def features(previous,t,exposure):
    """Return H and log(X/H). Exposures multiply both H and X."""
    x=previous+.5
    h=np.outer(x.sum(axis=1),x.sum(axis=0))/x.sum()
    ratio=calendar.monthrange(2013,t)[1]/calendar.monthrange(2013,t-1)[1] if exposure=='calendar' else 1.
    return (ratio*h).ravel(),np.log(x/h).ravel()
def slope(records,which):
    def derivative(beta):
        terms=[]
        for y,h,w in records:
            m=h*np.exp(beta*w)
            g=m-y if which=='poisson' else DESIGN.split(y,m).derivatives[0]
            terms.append(float(g@w))
        return sum(terms)
    lo=0.;hi=2.
    if derivative(lo)>=0:return 0.
    if derivative(hi)<=0:return 2.
    for _ in range(52):
        mid=.5*(lo+hi)
        if derivative(mid)>0:hi=mid
        else:lo=mid
    return .5*(lo+hi)
def fit(src,out):
    # This step opens only the first six monthly tables.
    out.mkdir(parents=True,exist_ok=True)
    train={t:read(src,t) for t in range(1,7)}
    models={}
    for exposure in EXPOSURES:
        records=[(train[t].ravel(),*features(train[t-1],t,exposure)) for t in range(2,7)]
        coefs=dict(independence=0.,carry=1.,poisson=slope(records,'poisson'),pair=slope(records,'pair'))
        models[exposure]=coefs
    obs={month(src,t).name:sha(month(src,t)) for t in train}
    record(out/'fit.json',dict(models=models,training_files=obs,features='Jan through May',fitting_outcomes='Feb through Jun'))
    print('Fitted on February-June',models)
def forecast(src,out):
    locked=get(out/'fit.json')
    for k,v in locked['training_files'].items():assert sha(src/k)==v
    files={}
    for t in range(7,13):
        # A new forecast can use the previous observed month.
        previous=read(src,t-1)
        rows=[]
        for exposure in EXPOSURES:
            h,w=features(previous,t,exposure)
            for name in METHODS:
                m=h*np.exp(locked['models'][exposure][name]*w)
                assert len(m)==63 and np.all(m>0)
                for j,v in enumerate(m):
                    rows.append(dict(month=t,origin_index=j//21,dest_index=j%21,exposure=exposure,model=name,prediction=float(v)))
        file=out/('forecast_%02d.csv'%t)
        write_table(file,rows)
        files[file.name]=dict(sha256=sha(file),input_month=t-1,source_hash=sha(month(src,t-1)))
    record(out/'forecasts.json',dict(fit_sha256=sha(out/'fit.json'),forecasts=files))
    print('Saved raw predictions before scoring:',len(files),'months')
def score(src,out):
    lock=get(out/'forecasts.json')
    assert sha(out/'fit.json')==lock['fit_sha256']
    rows=[]; fits=get(out/'fit.json')['models']
    # Fixed shifts in log rates indexed by alphabetically ordered origins and
    # the predetermined destination order. No shift depends on observations.
    shift=np.array([-.4,.05,.27])[:,None]+.35*np.cos(np.arange(21))[None,:]
    for t in range(7,13):
        f=out/('forecast_%02d.csv'%t)
        detail=lock['forecasts'][f.name]
        assert sha(f)==detail['sha256'] and detail['input_month']==t-1
        assert sha(month(src,t-1))==detail['source_hash']
        with f.open(encoding='utf-8') as h:vals=list(csv.DictReader(h))
        y=read(src,t).ravel()
        for exp in EXPOSURES:
            for k in METHODS:
                z=[r for r in vals if r['exposure']==exp and r['model']==k]
                assert len(z)==63 and all(int(r['origin_index'])*21+int(r['dest_index'])==i and int(r['month'])==t for i,r in enumerate(z))
                m=np.array([float(r['prediction']) for r in z])
                r=DESIGN.split(y,m)
                shifted=DESIGN.split(y,m*np.exp(shift.ravel()))
                assert abs(r.terms[0]-shifted.terms[0])/y.sum()<1e-10
                rows.append(dict(month=t,exposure=exp,model=k,beta=fits[exp][k],n=int(y.sum()),pred_total=m.sum(),
                  pair=r.terms[0],share=r.terms[1],total=r.terms[2],full=r.loss,shifted_full=shifted.loss,
                  shifted_pair=shifted.terms[0],relative_residual=r.residual,steps=r.steps,additivity_per_record=abs(r.terms.sum()-r.loss)/y.sum(),
                  shift_per_record=abs(r.terms[0]-shifted.terms[0])/y.sum()))
    write_table(out/'monthly.csv',rows)
    agg=[]
    for exp in EXPOSURES:
        for k in METHODS:
            v=[r for r in rows if r['model']==k and r['exposure']==exp]
            n=sum(r['n'] for r in v)
            assert len(v)==6
            agg.append(dict(exposure=exp,model=k,beta=fits[exp][k],n=n,
                **{c:1000*sum(r[c] for r in v)/n for c in ('pair','share','total','full','shifted_full','shifted_pair')}))
    write_table(out/'held_out.csv',agg)
    for row in agg:print(row['exposure'],row['model'],' '.join('%s=%.5f'%(k,row[k]) for k in ('beta','pair','share','total','full','shifted_full')))
    common={'max_'+k:float(max(r[k] for r in rows)) for k in ('relative_residual','additivity_per_record','shift_per_record')}
    for exp in EXPOSURES:
        v={(r['month'],r['model']):r for r in rows if r['exposure']==exp}
        common[exp]={}
        for k in ('pair','share','total','full'):
            for a,b in (('pair','poisson'),('pair','carry'),('poisson','carry'),('carry','independence')):
                common[exp][k+'_'+a+'_below_'+b]=sum(int(v[t,a][k]<v[t,b][k]) for t in range(7,13))
    record(out/'score.json',common)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--out',type=Path,default=Path('flight_check'))
    p.add_argument('--step',choices=['fit','forecast','score','all'],default='all')
    a=p.parse_args()
    for task in (fit,forecast,score):
        if a.step in (task.__name__,'all'):task(a.source,a.out)

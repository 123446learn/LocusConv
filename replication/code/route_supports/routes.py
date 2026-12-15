"""Recompute Tables for the support sensitivity analysis using only archived flight counts."""
import argparse
import calendar
import csv
import hashlib
import io
import zipfile
from pathlib import Path
import numpy as np

def table(z, month):
    path = 'extensions/flight_inputs/month_%02d.csv' % month
    b = z.read(path)
    rows = list(csv.reader(io.StringIO(b.decode('utf8'))))
    a = np.array([r[1:] for r in rows[1:]], float)
    assert [r[0] for r in rows[1:]] == ['EWR', 'JFK', 'LGA']
    assert a.shape == (3, 21) and np.all(a >= 0) and np.all(a == np.rint(a))
    return a, tuple(rows[0][1:]), dict(month=month, file=path, sha256=hashlib.sha256(b).hexdigest())

def supports(january):
    order = np.argsort(-january, axis=0, kind='stable')
    rank = np.argsort(order, axis=0, kind='stable')
    return dict(complete=rank < 3, active=january > 0, top2=rank < 2, top1=rank < 1)

def rank(mask):
    i, j = np.where(mask)
    A = np.c_[np.eye(3)[i], np.eye(21)[j]]
    assert A.sum(0).min() > 0
    return int(np.linalg.matrix_rank(A))

def balance(m, y):
    """Positive matrix scaling on the allowed cells, verified against both observed margins."""
    r = y.sum(1, keepdims=True)
    c = y.sum(0, keepdims=True)
    assert r.min() > 0 and c.min() > 0
    out = m.copy()
    for _ in range(4000):
        out *= r / out.sum(1, keepdims=True)
        out *= c / out.sum(0, keepdims=True)
        err = max(np.max(np.abs(out.sum(1, keepdims=True) / r - 1)),
                  np.max(np.abs(out.sum(0, keepdims=True) / c - 1)))
        if err < 1e-13:
            assert np.array_equal(out > 0, m > 0)
            return out
    raise RuntimeError("Scaling did not converge")

def model_inputs(past, allow, month):
    # month is the target month. Use the preceding month and known calendar lengths.
    a = calendar.monthrange(2013,month)[1] / calendar.monthrange(2013,month-1)[1]
    x = (past + 0.5) * allow
    h = balance(allow.astype(float), x)
    feature = np.zeros_like(h)
    feature[allow] = np.log(x[allow] / h[allow])
    return a*h, feature

def loss(y, p):
    use = p > 0
    assert np.all(y[~use] == 0.0)
    nz = y > 0
    return float((p-y).sum() + (y[nz] * np.log(y[nz]/p[nz])).sum())

def split(y, p):
    u = balance(p,y)
    v = p * y.sum() / p.sum()
    pair, share, total, full = loss(y,u),loss(u,v),loss(v,p),loss(y,p)
    assert abs(pair+share+total-full) < 1e-7
    return np.array([pair,share,total,full])

def estimate(train, allow, objective):
    batches = [(model_inputs(train[i-2], allow, i), train[i-1]*allow) for i in range(2,7)]
    def derivative(beta):
        g=0.
        for (h, feature), y in batches:
            pred=h*np.exp(beta*feature)
            if objective == 'pair':
                pred=balance(pred,y)
            elif objective == 'pair_shares':
                pred*=y.sum()/pred.sum()
            g+=float(((pred-y)*feature).sum())
        return g
    lo, hi=0.,2.
    if derivative(lo) >= 0: return lo
    if derivative(hi) <= 0: return hi
    for _ in range(48):
        mid=.5*(hi+lo)
        if derivative(mid) > 0: hi=mid
        else: lo=mid
    return .5*(hi+lo)

def write(d, name, rows):
    with (d/(name+'.csv')).open('w', newline='', encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main(z,d):
    train=[]; raw=[]
    for month in range(1,7):
        a,names,r=table(z,month)
        if month==1: dest=names
        assert dest==names
        train.append(a); raw.append(r)
    masks=supports(train[0])
    fits={}; fits_table=[]; edges=[]
    for tag,allow in masks.items():
        n=int(allow.sum()); k=rank(allow); df=n-k
        assert df==dict(complete=40,active=36,top2=19,top1=0)[tag]
        for i,j in zip(*np.where(allow)):
            edges.append(dict(graph=tag,origin=['EWR','JFK','LGA'][i],destination=dest[j]))
        betas=dict(balanced=0.,carry=1.)
        if df:
            for name in ['poisson','pair_shares','pair']:
                betas[name]=estimate(train,allow,name)
        fits[tag]=betas
        for method,beta in betas.items():
            fits_table.append(dict(graph=tag,edges=n,rank=k,components=24-k,free=df,method=method,beta=beta))
    write(d,'supports',edges)
    write(d,'fits',fits_table)
    # Only now are July through December read, one month after forecasting each.
    monthly=[]; diagnostics=[]; past=train[-1]
    sums={}
    for month in range(7,13):
        predictions={}
        for tag,allow in masks.items():
            h,f=model_inputs(past,allow,month)
            for method,beta in fits[tag].items():
                predictions[tag,method]=h*np.exp(beta*f)
        ref=predictions['complete','carry']
        for tag,allow in masks.items():
            carry=predictions[tag,'carry']
            null=predictions[tag,'balanced']
            error=max(float(np.max(np.abs((carry-null).sum(ax)))) for ax in (0,1))
            assert error<1e-7
            assert np.max(np.abs(carry-ref*allow))<1e-8
            i,j=np.where(allow)
            a=np.c_[np.eye(3)[i], np.eye(21)[j]]
            phi=np.log(carry[allow]/null[allow])
            residual=float(np.linalg.norm(phi-a@np.linalg.lstsq(a,phi,rcond=None)[0]))
            assert (residual>1.e-8)==(tag!='top1')
            diagnostics.append(dict(month=month,graph=tag,max_forecast_margin_error=error,
                                    feature_residual_norm=residual))
        obs,names,r=table(z,month)
        assert dest==names
        raw.append(r)
        for (tag,method),p in predictions.items():
            allow=masks[tag]
            if tag=='top1': assert np.max(np.abs(p-ref*allow))<1e-8
            for target in ['within','common']:
                y=obs*allow if target=='within' else obs
                pred=p if target=='within' else np.where(allow,p,ref)
                if target=='common' and method=='carry': assert np.max(np.abs(pred-ref))<1e-8
                values=split(y,pred)
                monthly.append(dict(month=month,graph=tag,evaluation=target,method=method,
                    n=int(y.sum()),pred_total=pred.sum(),pair=values[0],share=values[1],total=values[2],full=values[3]))
                key=tag,target,method
                sums[key]=sums.get(key,np.zeros(5))+np.r_[values,y.sum()]
        past=obs
    write(d,'diagnostics',diagnostics)
    write(d,'inputs',raw)
    write(d,'monthly',monthly)
    out=[]
    for (tag,target,method),v in sums.items():
        n=int(v[4]); a=v[:4]*1000/n
        ref=sums[tag,target,'carry'][:4]*1000/n
        if target=='common': assert n==170618
        out.append(dict(graph=tag,evaluation=target,method=method,n=n,pair=a[0],share=a[1],
                        total=a[2],full=a[3],pair_minus_carry=a[0]-ref[0],full_minus_carry=a[3]-ref[3]))
    write(d,'summary',out)
    # Independent checksum of the four pre-existing full-support calendar controls.
    archived=csv.DictReader(io.StringIO(z.read('extensions/flights/held_out.csv').decode('utf8')))
    for row in archived:
        if row['exposure']!='calendar':continue
        method='balanced' if row['model']=='independence' else row['model']
        a=next(u for u in out if u['graph']=='complete' and u['method']==method and u['evaluation']=='within')
        for field in ['pair','share','total','full']:assert abs(a[field]-float(row[field]))<1e-8
        assert abs(fits['complete'][method]-float(row['beta']))<1e-8
    print('Maximum airport margin error among fixed forecasts',max(u['max_forecast_margin_error'] for u in diagnostics))
    print('Validated %d monthly rows, %d summary rows and the original calendar controls.'%(len(monthly),len(out)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--submission',required=True,type=Path,help='Folder containing Electronic_tables.zip')
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.submission/'Electronic_tables.zip')as z: main(z,args.out)

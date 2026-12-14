"""Offline audit of reported outcomes from the supplied event flags and matrices. No training or model inference."""
import calendar,csv,gzip,hashlib,io,json,math,os,statistics,sys,zipfile
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def fetch(name):
    if ROOT.is_dir():return (ROOT/name).read_bytes()
    with zipfile.ZipFile(ROOT) as z:return z.read(name)
def require(ok,reason):
    if not ok:raise ValueError(reason)
def same(a,b,tol=1e-10):
    require(math.isfinite(a) and abs(a-b)<=tol,'Unexpected value %.14g vs %.14g'%(a,b))
def rows(name):
    return list(csv.DictReader(io.StringIO(fetch(name).decode('utf-8-sig'))))
def average(vals):return statistics.fmean(vals)
def manuscript():
    terms={tuple(int(x[n]) for n in ('pair','bin_share','block_total')):x['model'] for x in rows('inputs/terms.csv')}
    require(len(terms)==8,'Missing objective')
    idx={};seen=defaultdict(set);n=0
    with gzip.open(io.BytesIO(fetch('inputs/calls.csv.gz')),'rt',encoding='ascii',newline='') as f:
        table=csv.reader(f);require(next(table)==['study','chrom','model','seed','kb','bin25','truth','default','fixed','normal'],'Bad event header')
        for r in table:
            st,ch,m,s,w,i,y,p,q,_=r;k=st,ch,m,s,w
            if i in seen[k]:raise ValueError('Duplicated bin')
            seen[k].add(i)
            if k not in idx:idx[k]=[0,0,0,0,0]
            c=idx[k];yy=y=='1';pp=p=='1';qq=q=='1'
            c[0]+=yy;c[1]+=pp;c[2]+=yy and pp;c[3]+=qq;c[4]+=yy and qq;n+=1
    ref=rows('inputs/counts.csv')
    require(len(idx)==len(ref)==924,'Wrong number of scoring rows')
    grouped=defaultdict(list)
    for r in ref:
        k=tuple(r[i] for i in ('study','chrom','model','seed','kb'))
        y,p,h,q,j=idx.pop(k)
        require([y,p,h,q,j]==[int(r[z]) for z in ('truth','calls','tp','budget_calls','budget_tp')],'Call count discrepancy')
        f1=2*h/(p+y)
        for value,z in [(f1,'f1'),(h/p,'precision'),(h/y,'recall')]:same(value,float(r[z]))
        if r['seed']!='mean3':grouped[r['study'],int(r['kb']),r['model']].append(f1)
    require(not idx,'Unmatched events')
    result={}
    for st,nc in (('RPE',6),('H9',5)):
        for w in (250,500):
            modes=list(terms.values())+['Full','Linear','Normal','Template']
            for m in modes:require(len(grouped[st,w,m])==nc*(1 if m in ('Normal','Template') else 3),'Incomplete seeds')
            f={m:average(grouped[st,w,m]) for m in modes}
            gains=[100*(f[terms[1,b,t]]-f[terms[0,b,t]]) for b in (0,1) for t in (0,1)]
            if w==250:
                require(min(gains)>0,'Check the signs of the conditional contrasts')
                same(average(gains),{'RPE':3.80,'H9':4.12}[st],.005)
                same(100*(f['Full']-f['Off']),{'RPE':3.16,'H9':5.73}[st],.005)
                if st=='H9':
                    for key,v in [('Linear',.4081),('Template',.3767),('BlockShape',.3510)]:same(f[key],v,.00005)
            result[st+'_'+str(w)]=dict(f1=f,adding_pair_pp=gains,mean_pair_pp=average(gains),nb_gain_pp=100*(f['Full']-f['Off']))
    return dict(events=n,scores=len(ref),studies=result)
def intensity():
    err=defaultdict(dict)
    for r in rows('inputs/by_map.csv'):
        a=float(r['mse']);same(a,float(r['within_mse'])+float(r['distance_mse']))
        err[(r['study'],r['chrom'],r['seed'])][r['model']]=math.sqrt(a)
    require(len(err)==33 and all(len(v)==8 for v in err.values()),'Missing map')
    result={}
    for st,n in [('RPE',18),('H9',15)]:
        data=[v for k,v in err.items() if k[0]==st];require(len(data)==n,'Missing fits')
        stats={}
        for p,(base,t,b,bt) in enumerate([('Off','BlockTotal','BinShare','Margins'),('Profiled','PairTotal','BlockShape','Poisson')]):
            x=[r[t]-r[base] for r in data];y=[r[bt]-r[b] for r in data]
            require(max(x)<0 and (min(y)>0 if st=='H9' else max(y)<0),'Check the interaction')
            stats['pair_'+str(p)]=dict(no_shares=average(x),with_shares=average(y),interaction=average(y)-average(x),
                 reversals=sum(a*b<0 for a,b in zip(x,y)),conditions=[average(r[m] for r in data) for m in (base,t,b,bt)])
        stats['reduction_percent']=100*(1-average(r['Poisson'] for r in data)/average(r['Profiled'] for r in data))
        same(stats['reduction_percent'],72.4 if st=='RPE' else 60.1,.05)
        result[st]=stats
    return result
def margins(v):
    return [sum(v[i*21:i*21+21]) for i in range(3)],[sum(v[j::21]) for j in range(21)]
def D(x,y):
    return math.fsum(a*math.log(a/b)+b-a if a>0 else b for a,b in zip(x,y))
def decompose(y,pred):
    total=sum(y);r,c=margins(y)
    full=D(y,pred);scaled=[v*total/sum(pred) for v in pred];u=scaled[:]
    for _ in range(2000):
        row,_=margins(u)
        for i in range(63):u[i]*=r[i//21]/row[i//21]
        _,col=margins(u)
        for i in range(63):u[i]*=c[i%21]/col[i%21]
        if max(abs(a-b) for a,b in zip(margins(u)[0],r))<1e-9:break
    else:raise ValueError('Margin fitting failed')
    parts=(D(y,u),D(u,scaled),D(scaled,pred));same(sum(parts),full,1e-7)
    return parts+(full,)
def flights():
    counts={}
    for t in range(1,13):
        a=list(csv.reader(io.StringIO(fetch('flights/month_%02d.csv'%t).decode('utf-8-sig'))))
        require(len(a)==4 and len(a[0])==22,'Flight support mismatch')
        order=(a[0],tuple(r[0] for r in a[1:]))
        if t==1:initial=order
        require(order==initial,'Airport order changed')
        counts[t]=[int(v) for row in a[1:] for v in row[1:]]
    require(sum(map(sum,counts.values()))==336776,'Check flight data')
    n=sum(sum(counts[t]) for t in range(7,13));require(n==170618,'Check forecast months')
    result={}
    for q in rows('inputs/held_out.csv'):
        name=q['exposure']+'_'+q['model'];beta=float(q['beta']);sums=[0.]*4
        for month in range(7,13):
            x=[a+.5 for a in counts[month-1]];r,c=margins(x)
            h=[a*b/sum(x) for a in r for b in c]
            require(max(abs(u-v) for k,l in zip(margins(h),margins(x)) for u,v in zip(k,l))<1e-8,'Equal-margin control failed')
            shift=calendar.monthrange(2013,month)[1]/calendar.monthrange(2013,month-1)[1] if q['exposure']=='calendar' else 1.
            pred=[shift*a*(b/a)**beta for a,b in zip(h,x)]
            loss=decompose(counts[month],pred)
            sums=[a+b for a,b in zip(sums,loss)]
        values=dict(zip(('pair','share','total','full'),[1000*a/n for a in sums]))
        for k,v in values.items():same(v,float(q[k]),2e-8)
        result[name]=values
    require(len(result)==8,'Missing forecast')
    prev=result['raw_carry'];adj=result['calendar_carry']
    for k in ('pair','share'):same(prev[k],adj[k])
    change=100*(1-adj['total']/prev['total'])
    same(change,85.1,.05)
    return dict(held_out=n,losses=result,total_reduction_percent=change)
def main():
    manifest=json.loads(fetch('CHECKSUMS.json'))
    for p,h in manifest['files'].items():require(hashlib.sha256(fetch(p)).hexdigest()==h,'Input mismatch: '+p)
    m=manuscript();i=intensity();a=flights()
    if '--json' in sys.argv:
        print(json.dumps(dict(version=manifest['source'],localization=m,intensity=i,flights=a),indent=2,allow_nan=False));return
    print('PASS   %s event rows and %s score rows, 11 chromosomes, 250 and 500 kb.'%(format(m['events'],','),m['scores']))
    for study in ('RPE','H9'):
        v=m['studies'][study+'_250']
        print('       %s  250 kb   pair effect %+.4f pp   NB effect %+.4f pp'%(study,v['mean_pair_pp'],v['nb_gain_pp']))
    f=m['studies']['H9_250']['f1']
    print('       H9   250 kb   normal regression %.4f   template %.4f   pair + shares %.4f'%(f['Linear'],f['Template'],f['BlockShape']))
    print('PASS   H9 reversals out of 15 matched settings: pair off %d, pair on %d.'%(i['H9']['pair_0']['reversals'],i['H9']['pair_1']['reversals']))
    print('PASS   Routes: %.3f vs %.3f pair loss per 1,000 records at matched margins.'%(a['losses']['raw_independence']['pair'],a['losses']['raw_carry']['pair']))
    print('       Month-length adjustment reduced the total term by %.1f%%.'%a['total_reduction_percent'])
    print('Scope: archived events and errors, and flights with fixed coefficients. No network training or inference.')
if __name__=='__main__':main()

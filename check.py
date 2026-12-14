"""Check a local copy offline. All inputs are read-only. Choose a fresh output directory."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, platform, shutil, sys, time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EXT=ROOT/'revision'
DEMO=ROOT/'demo'
REF=ROOT/'reference'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readj(p):return json.loads(p.read_bytes())
def store(p,obj):p.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8'))
def versions():
    items={}
    for n in ('numpy','scipy','pandas','torch','scikit-image','matplotlib','pillow'):
        try:items[n]=metadata.version(n)
        except metadata.PackageNotFoundError:items[n]=None
    return items

def verify(require_demo=True):
    checks=readj(ROOT/'SHA256.json')
    arrays={n for n in checks if n.startswith('demo/') and n.endswith('.npz')}
    missing={n for n in arrays if not (ROOT/n).is_file()}
    if missing:
        if require_demo or missing!=arrays:
            raise ValueError('Example arrays are missing or incomplete. Run restore_example.py with KBS_demo_arrays.zip.')
        checks={n:h for n,h in checks.items() if n not in missing}
    for rel,expected in checks.items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or sha(p)!=expected:
            raise ValueError('Integrity check failed for '+rel)
    return {'verified_files':len(checks),'external_arrays_absent':len(missing),'manifest':sha(ROOT/'SHA256.json')}

def compare_csv(actual,expected,ignore=(),atol=2e-9,rtol=2e-10):
    def rows(p):
        with p.open('r',encoding='utf-8-sig',newline='') as fp:return list(csv.reader(fp))
    x,y=rows(actual),rows(expected)
    if len(x)!=len(y) or not x or x[0]!=y[0]:raise AssertionError('Rows or columns differ: '+expected.name)
    n=0;worst=0.
    for i,(row,ref) in enumerate(zip(x[1:],y[1:]),2):
        if not len(row)==len(ref)==len(x[0]):raise AssertionError('Nonrectangular table')
        for col,u,v in zip(x[0],row,ref):
            if col in ignore:continue
            try:a,b=float(u),float(v)
            except ValueError:
                if u!=v:raise AssertionError((expected.name,i,col,u,v))
                continue
            if not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>atol+rtol*abs(b):
                raise AssertionError((expected.name,i,col,u,v))
            worst=max(worst,abs(a-b));n+=1
    return {'rows':len(x)-1,'numeric_cells':n,'maximum_absolute_error':worst}

def demo(out,backend):
    import numpy as np
    from predict import predict,compare,load_arrays,RTOL,ATOL
    folder=out/'predictions';folder.mkdir()
    stats={}
    for spec in readj(DEMO/'sources.json')['examples']:
        key=spec['id'];p=DEMO/(key+'.npz')
        pp,result=predict(p,backend)
        if len(pp)!=spec['pairs'] or not np.array_equal(pp,load_arrays(p)['pp']):
            raise AssertionError('Pair support changed')
        np.savez_compressed(folder/(key+'.npz'),pp=pp,**result)
        ref=load_arrays(DEMO/(key+'_expected.npz'))
        stats[key]=compare(result,ref)
        print('Prediction',key,len(pp),'max abs',max(v['max_abs'] for v in stats[key].values()),flush=True)
    summary={'backend':backend,'rtol':RTOL,'atol':ATOL,'outputs':stats}
    if backend=='cuda':
        import torch
        summary['gpu']=torch.cuda.get_device_name(0)
    return summary

def graph(out):
    import check_graph
    check_graph.check(out/'graph')
    c=readj(out/'graph/controls.json');r=readj(REF/'graph/controls.json')
    if c['graphs']!=33861 or c['rank_enumeration']!=r['rank_enumeration'] or c['rejected']!=r['rejected']:
        raise AssertionError('Graph controls disagree with the archive.')
    ex=compare_csv(out/'graph/checks.csv',REF/'graph/checks.csv',
                   ignore=('minimum_mass_feasible','grad_error','hessian_error','endpoint_invariance','relative_residual','add_error_per_count'))
    if ex['rows']!=8 or max(c['maxima'].values())>1e-6:raise AssertionError(c)
    return {'enumerated':c['graphs'],'rejections':len(c['rejected']),'comparisons':ex,'maxima':c['maxima']}

def flights(out):
    import monthly
    src=out/'flight_inputs'
    shutil.copytree(ROOT/'flight_inputs',src)
    d=out/'flights'
    for task in (monthly.fit,monthly.forecast,monthly.score):task(src,d)
    per=compare_csv(d/'monthly.csv',REF/'flights/monthly.csv',ignore=('steps',))
    total=compare_csv(d/'held_out.csv',REF/'flights/held_out.csv')
    if per['rows']!=48 or total['rows']!=8:raise AssertionError('Incomplete forecast evaluation.')
    return {'month_rows':per,'held_out_rows':total}

def transfer(out,tables):
    if not tables or not tables.is_file() or sha(tables)!=readj(ROOT/'companions.json')['tables_sha256']:
        raise ValueError('Supply the matching revised Electronic_tables.zip with --tables.')
    import transfer as moves
    import independent
    moves.main(tables,out/'transfer')
    comparisons={p.name:compare_csv(out/'transfer'/p.name,p,atol=1e-9,rtol=1e-10)
                 for p in sorted((REF/'transfer').glob('*.csv'))}
    if len(comparisons)!=5:raise AssertionError('Incomplete transfer references.')
    independent.main(tables,out)
    v=readj(out/'audit.json')
    if [v['transfer'][x] for x in ('contrast_estimates','omissions','macro_agreements')]!=[4240,2662,64]:
        raise AssertionError('Incomplete independent audit.')
    return {'archive':sha(tables),'tables':comparisons,'independent':v}

def original(out):
    this=sys.path[:]
    try:
        sys.path.insert(0,str(ROOT/'legacy'))
        from switch_demo import check
        check()
    finally:sys.path[:]=this
    return {'four_bin_gradients':'passed'}

def main():
    if sys.version_info[:2]<(3,11):raise SystemExit('Use Python 3.12. Python below 3.11 lacks hashlib.file_digest.')
    if not __debug__:raise SystemExit('Do not use Python -O or PYTHONOPTIMIZE. They disable numerical checks.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',choices=('verify','demo','numbers','all','transfer'),default='demo',
        help='all = demo, four-bin, graph and flights. transfer = graph, flights and the study-level table audit.')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--backend',choices=('torch','cuda','numpy'),default='torch')
    ap.add_argument('--tables',type=Path)
    a=ap.parse_args()
    if a.tables and a.task!='transfer':ap.error('--tables is used with --task transfer.')
    if a.task=='transfer' and not a.tables:ap.error('--task transfer needs --tables Electronic_tables.zip.')
    for k in ('CONTACT_STUDY','CONTACT_FIGURES'):os.environ.pop(k,None)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    sys.dont_write_bytecode=True
    out=a.output.resolve()
    if out==ROOT or any(out.is_relative_to(ROOT/x) for x in ['legacy','demo','revision','flight_inputs','reference','adapt_cpu']):
        raise SystemExit('Choose a fresh directory outside the input folders.')
    out.mkdir(parents=True,exist_ok=False)
    report={'started_utc':now(),'system':platform.system(),'release':platform.release(),'architecture':platform.machine(),
            'python':platform.python_version(),'versions':versions(),'task':a.task,'success':False,'tests':{}}
    sys.path.insert(0,str(EXT))
    start=time.monotonic()
    def step(name,fn,*args):
        print('Checking',name,flush=True)
        t=time.monotonic()
        report['tests'][name]=fn(*args)
        report['tests'][name]['seconds']=round(time.monotonic()-t,4)
        store(out/'report.json',report)
    try:
        step('integrity',verify,a.task in ('demo','all'))
        if a.task in ('demo','all'):step('inference',demo,out,a.backend)
        if a.task=='all':step('switch',original,out)
        if a.task in ('all','numbers','transfer'):step('graph',graph,out)
        if a.task in ('all','numbers','transfer'):step('flights',flights,out)
        if a.task=='transfer':step('transfer',transfer,out,a.tables.resolve())
        report['success']=True
    except BaseException as e:
        report['error']=type(e).__name__+': '+str(e)
        raise
    finally:
        report.update(finished_utc=now(),elapsed_seconds=round(time.monotonic()-start,4))
        store(out/'report.json',report)
        print('KBS_REPORT '+json.dumps(report,separators=(',',':'),allow_nan=False),flush=True)
if __name__=='__main__':main()

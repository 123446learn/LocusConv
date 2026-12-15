"""Check the fixed lists and estimate paired spatial intervals in three backgrounds."""
from pathlib import Path
import os,sys,json,hashlib,itertools,concurrent.futures as cf
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;D=Path(os.environ.get('TRANSFER_DIR',O))
sys.path.insert(0,os.environ.get('LOCUS_LEGACY',str(O)))
import analyse
from exact import verify
arms=['Off','Profiled','BinShare','BlockTotal','BlockShape','PairTotal','Margins','Poisson','Full','Linear','Normal','Template']
studies=['H9','PP2','HeLa'];analyse.MAIN=arms
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(df,n):
 f=D/(n+'.csv')
 if f.exists():
  pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(f),check_dtype=False,rtol=1e-8,atol=1e-9)
 else:df.to_csv(f,index=False,lineterminator='\n')
def run(st,kb,ng,raw,z):
 sub=z.query('study==@st and kb==@kb');seed=261215+ng*100+studies.index(st)
 x,g=analyse.boot(sub,ng,np.random.default_rng(seed),10000)
 t=raw.query('study==@st and kb==@kb').groupby('model').f1.mean().loc[arms]
 np.testing.assert_allclose(x[0,:,0],t,rtol=0,atol=1e-10)
 v=x[:,:,0]*100
 diffs=np.stack([v[:,a]-v[:,b]for a,b in [(1,0),(4,2),(5,3),(7,6)]],axis=1)
 vals=np.c_[diffs.mean(1),diffs,v[:,4]-v[:,7],v[:,4]-v[:,9]]
 assert np.isfinite(vals).all()
 rec=[]
 for i,name in enumerate(['Mean pair effect','Pairs - structure','Pairs added to shares','Pairs added to total','Pairs added to shares and total','Pairs + shares - full Poisson','Pairs + shares - regression']):
  a=vals[:,i];lo,hi=np.quantile(a[1:],[.025,.975])
  rec.append(dict(study=st,kb=kb,group_mb=2.5*ng,contrast=name,estimate=a[0],low=lo,high=hi,draws=10000,rng=seed))
 return rec,vals[:,0],[dict(study=st,kb=kb,group_mb=2.5*ng,**r)for r in g]
def main():
 x=verify();f=D/'exact.json'
 if not f.exists():f.write_text(json.dumps(x,indent=2),encoding='utf8')
 else:assert json.loads(f.read_bytes())['zero_based_pivot_columns']==x['zero_based_pivot_columns']
 if (D/'scored').exists():
  parts=sorted((D/'scored').glob('*'));assert len(parts)==12
  info=[]
  for t in parts:
   rec=json.loads((t/'done.json').read_bytes())
   assert rec['lock']==sha(D/'LOCK.json')and rec['code']==sha(O/'assess.py')
   assert all(sha(t/f)==h for f,h in rec['files'].items())
   info.append({k:v for k,v in rec.items()if k!='files'})
  for name in ['scores','blocks']:
   save(pd.concat([pd.read_csv(t/(name+'.csv'))for t in parts],ignore_index=True),name)
  (D/'panels.json').write_text(json.dumps(info,indent=2),encoding='utf8')
 sc=pd.read_csv(D/'scores.csv');bs=pd.read_csv(D/'blocks.csv')
 assert len(sc)==1008
 ix=['study','chrom','kb','model','seed']
 x=bs.groupby(ix)[['tp','calls','truth','budget_tp','budget_calls']].sum()
 pd.testing.assert_frame_equal(x,sc.set_index(ix)[x.columns].sort_index(),check_dtype=False)
 assert np.allclose(2*sc.tp/(sc.truth+sc.calls),sc.f1)and not bs.duplicated(ix+['block']).any()
 assert bs.groupby(['study','chrom','kb','block']).truth.nunique().eq(1).all()
 raw=analyse.by_seed(sc);z=analyse.by_seed(bs);assert len(raw)==864
 means=raw.groupby(['study','kb','model'],as_index=False).mean(numeric_only=True)
 save(means,'means');save(raw.groupby(['study','kb','chrom','model'],as_index=False).mean(numeric_only=True),'chromosome')
 print(means.query("kb==250").pivot(index='model',columns='study',values='f1').round(5))
 with cf.ThreadPoolExecutor(max_workers=12)as pool:
  jobs={(st,kb,ng):pool.submit(run,st,kb,ng,raw,z)for st,kb,ng in itertools.product(studies,[250,500],[4,1])}
  rows=[];groups=[];joint=[]
  for kb,ng in itertools.product([250,500],[4,1]):
   results=[jobs[st,kb,ng].result()for st in studies]
   arr=np.stack([a[1]for a in results],axis=1)
   crit=np.quantile(abs(arr[1:]-arr[0]).max(axis=1),.95)
   for rec,vals,g in results:
    rows.extend(rec);groups.extend(g)
    joint.append(dict(**rec[0],sim_low=vals[0]-crit,sim_high=vals[0]+crit))
 save(pd.DataFrame(rows),'effects');save(pd.DataFrame(groups),'groups');save(pd.DataFrame(joint),'joint')
 print(pd.DataFrame(joint).query('group_mb==10').round(4).to_string(index=False))
if __name__=='__main__':main()

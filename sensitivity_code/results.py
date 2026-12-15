"""Verify every replicate and reconstruct Tables S14 and S15 from the exported score sheets."""
import numpy as np,pandas as pd,json,sys,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent
arms=['Off','Profiled','BlockShape']
names=['Structure only','Pairs','Pairs + shares']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def collect():
 files=sorted((O/'thin').glob('*.json'));assert len(files)==126,len(files)
 runs=[]
 for f in files:
  d=read(f);assert d['sha256']==sha(f.with_suffix('.csv')) and d['code']==sha(O/'depth.py') and d['build']==sha(O/'rebuild.py')
  runs.append(d)
 for kind,ext in [('scores','csv'),('distances','dist')]:
  df=pd.concat([pd.read_csv(f.with_suffix('.'+ext)) for f in files])
  df.to_csv(O/f'depth_{kind}.csv',index=False,float_format='%.12g')
 pd.DataFrame([{k:v for k,v in d.items()if k!='predictions'}for d in runs]).to_csv(O/'draws.csv',index=False)
 (O/'predictions.json').write_text(json.dumps([dict(draw=d['draw'],chrom=d['chrom'],sha256=d['predictions'])for d in runs],indent=2))
 rec=[read(f) for f in sorted((O/'cnn').glob('fold*/*.json'))]
 assert len(rec)==27 and len(set((r['fold'],r['seed'],r['order'],r['initial'])for r in rec))==9
 (O/'training.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='access'}for r in rec],indent=2))
 print('training maximum error',max(r['maxerr']for r in rec))
def extract():
 a=pd.read_csv(O/'cnn/scores.csv').query("seed!='mean3'");d=pd.read_csv(O/'depth_scores.csv')
 assert len(a)==198 and len(d)==2268
 assert not a.duplicated(['study','chrom','model','seed','kb']).any()
 assert not d.duplicated(['draw','chrom','model','seed','kb']).any()
 assert d.f1.notna().all()and a.f1.notna().all()
 def dif(g):
  q=g.f1.mean().unstack()[arms];q['pairs_pp']=100*(q.Profiled-q.Off);q['shares_pp']=100*(q.BlockShape-q.Profiled)
  return q
 byseed=dif(a.groupby(['study','kb','seed','model']))
 bych=dif(a.groupby(['study','kb','chrom','model']))
 cnn=dif(a.groupby(['study','kb','model']))
 thin=dif(d.groupby(['kb','draw','model']))
 for k,t in zip(('S14','cnn_chromosome','cnn_seed','depth_draws'),[cnn,bych,byseed,thin]):t.to_csv(O/f'{k}.csv',float_format='%.10g')
 full=thin.xs(0,level=1);low=thin[thin.index.get_level_values(1)>0]
 avg=low.groupby(level=0).mean();sd=low.groupby(level=0).std()
 s15=pd.concat({'full':full,'mean':avg,'sd':sd,'min':low.groupby(level=0).min(),'max':low.groupby(level=0).max()},names=['value'])
 s15.to_csv(O/'S15.csv',float_format='%.10g')
 print(cnn.round(6));print(s15.round(6))
 print('gain by chromosome',bych.pairs_pp.gt(0).groupby(level=[0,1]).sum().tolist())
 print('gain by seed',byseed.pairs_pp.round(3).tolist())
 print('support',pd.read_csv(O/'draws.csv').query('draw>0').removed_coarse.agg(['min','max','mean']).to_list())
 print(d.query("kb==250 and draw>0").groupby('model')[['precision','recall','shape','distance_pcc']].mean())
 print('full-depth vs thinned',100*(avg[arms]-full[arms]))
if __name__=='__main__':
 if (O/'thin').exists():collect()
 extract()

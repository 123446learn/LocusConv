"""Reproduce both sets of fixed-list effects and compare them on identical spatial draws."""
from effects import *
M=D/'matched'
def compute():
 data=[]
 for d in [D,M]:
  raw=pd.read_csv(d/'scores.csv');blocks=pd.read_csv(d/'blocks.csv')
  keys=['study','chrom','model','seed','kb','block','centers','truth']
  if d==D:ref=blocks[keys];base=raw[raw.model.isin(['Normal','Linear','Template'])]
  else:
   pd.testing.assert_frame_equal(ref,blocks[keys])
   pd.testing.assert_frame_equal(base,raw[raw.model.isin(['Normal','Linear','Template'])])
  data.append((analyse.by_seed(raw),analyse.by_seed(blocks)))
 def pair(st,kb,ng):
  results=[]
  for (raw,z),d in zip(data,[D,M]):
   sub=run(st,kb,ng,raw,z);v=sub[1]
   a=pd.read_csv(d/'joint.csv').query('kb==@kb and study==@st and group_mb==2.5*@ng')
   assert abs(float(a.estimate.iloc[0])-v[0])<1e-8
   results.append(v)
  return results[1]-results[0]
 out=[]
 with cf.ThreadPoolExecutor(max_workers=10) as pool:
  tasks={(s,k,g):pool.submit(pair,s,k,g)for s,k,g in itertools.product(studies,[250,500],[4,1])}
  for k,g in itertools.product([250,500],[4,1]):
   x=np.stack([tasks[s,k,g].result() for s in studies],axis=1)
   crit=np.quantile(abs(x[1:]-x[0]).max(axis=1),.95)
   for s,v in zip(studies,x[0]):out.append(dict(study=s,kb=k,group_mb=g*2.5,matched_minus_withheld=v,sim_lo=v-crit,sim_hi=v+crit))
 df=pd.DataFrame(out);print(df.query('group_mb==10').round(3))
 save(df,'paired_change')
if __name__=='__main__':compute()

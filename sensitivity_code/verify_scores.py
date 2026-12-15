"""Verify each reported new F1 result using only the standard library, without training."""
from pathlib import Path
from collections import defaultdict
import csv,statistics as stat,math,json,hashlib
O=Path(__file__).resolve().parent
A=['Off','Profiled','BlockShape']
def rows(name):
 with (O/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def verify(name,kind):
 data=rows(name);counts=defaultdict(dict)
 for r in data:
  key=(r['study'],int(r['kb']),int(r.get('draw','0')))
  index=(r['chrom'],r['seed'],r['model'])
  assert index not in counts[key]
  f1=2*int(r['tp'])/(int(r['calls'])+int(r['truth']))
  assert math.isclose(f1,float(r['f1']),abs_tol=1e-10)
  counts[key][index]=f1
 out={}
 for k,g in counts.items():
  q=[]
  for a in A:
   xs=[v for (chrom,seed,m),v in g.items() if seed!='mean3' and m==a]
   assert len(xs)==(18 if k[0]=='RPE' else 15)
   q.append(stat.mean(xs))
  out[k]=q+[100*(q[1]-q[0]),100*(q[2]-q[1])]
 print(kind,len(data),'F1 values matched to integer counts')
 return out
def compare(row,v):
 for k,x in zip(A+['pairs_pp','shares_pp'],v):assert abs(float(row[k])-x)<1e-7,(k,row[k],x)
def main():
 c=verify('cnn/scores.csv','CNN');d=verify('depth_scores.csv','Depth')
 assert len(c)==4 and len(d)==42
 for r in rows('S14.csv'):compare(r,c[r['study'],int(r['kb']),0])
 for r in rows('depth_draws.csv'):compare(r,d['RPE',int(r['kb']),int(r['draw'])])
 for r in rows('S15.csv'):
  k=int(r['kb']);v=r['value']
  arrays=[d['RPE',k,i]for i in range(1,21)]
  compare(r,d['RPE',k,0] if v=='full' else [getattr(stat,'stdev' if v=='sd'else v)(x) if v in ['sd','mean']else (min if v=='min'else max)(x)for x in zip(*arrays)])
 assert all(d['RPE',250,i][3]>0 and d['RPE',250,i][4]<0 for i in range(1,21))
 assert sum(d['RPE',500,i][3]>0 for i in range(1,21))==16
 checks=rows('transport.csv')
 assert len(checks)==49 and max(float(z['KL_identity'])for z in checks)<4.75e-16
 assert max(float(z[k])for k in ('projection','shift','KL_identity','split')for z in checks)<1.4e-15
 print('S14, S15, all paired draws and archived transport bounds verified.')
if __name__=='__main__':main()

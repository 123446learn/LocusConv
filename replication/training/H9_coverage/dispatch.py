from pathlib import Path
import os,sys,subprocess,time,concurrent.futures as cf
from roster_h9 import *
def call(*args):
 subprocess.run([sys.executable,'-B','-X','utf8',*args],check=True,cwd=O)
def train(job):
 c,t=job
 call('train_h9.py',c,t)
def run():
 prepare()
 for levels,n in [(['100','200'],3),(['400'],2)]:
  with cf.ThreadPoolExecutor(max_workers=n) as pool:
   tasks=[(c,t)for t in levels for c in HC]
   list(pool.map(train,tasks))
 seals={}
 for c in HC:
  for t in amounts:
   d=ROOT/'fit'/c/t;f=d/'lock.json';r=J(f);assert r['coverage']==sha(ROOT/'inputs_v2.json')
   verify(d/'pred.npz',r['pred']);verify(d/'weights.npz',r['weights'])
   for a in r['schedule'].values():assert set(map(tuple,sum(a,[])))==set(included(c)[:int(t)*2//5])
   seals[c+'_'+t]=sha(f)
 if not(ROOT/'LOCK.json').exists():put(ROOT/'LOCK.json',dict(locks=seals,time=time.time()))
 assert J(ROOT/'LOCK.json')['locks']==seals
 if (O/'score_h9.py').is_file():call('score_h9.py')
if __name__=='__main__':run()

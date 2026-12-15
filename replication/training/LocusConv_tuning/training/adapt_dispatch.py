from adapt_data import *
import subprocess
def worker(t):
 st,c=t;rec=D/'fits'/f'{st}_{c}'
 if not all((rec/l/'done.json').exists()for l in budgets):
  (D/'logs').mkdir(exist_ok=True)
  with (D/f'logs/{st}_{c}.log').open('w')as g:
   subprocess.run([sys.executable,'-B','-u',str(O/'adapt_fit.py'),st,c],check=True,stdout=g,stderr=subprocess.STDOUT)
 print(st,c,'complete',flush=True)
if __name__=='__main__':
 assert not(D/'PREDICTIONS.json').exists()
 with cf.ThreadPoolExecutor(3)as pool:
  futures=[pool.submit(worker,t) for t in [(st,c)for st in studies for c in CH]]
  for f in cf.as_completed(futures):f.result()
 files={}
 for st in studies:
  for c in CH:
   for l in budgets:
    r=D/'fits'/f'{st}_{c}'/l
    p=r/'done.json';a=J(p);assert a['data']==sha(D/'DATA.json')and a['train']==sha(O/'adapt_fit.py')
    assert a['weights']==sha(r/'states.pt') and a['pred']==sha(r/'pred.npz')
    assert a['roster']==J(D/'roster.json')[st+'_'+c][:budgets[l]] and all(j!=c for j,b in a['roster'])
    assert set(a['access'])=={f'{st}_{j}_{b}.npz'for j,b in a['roster']}
    assert len(a['spec'])==18 and len(a['trace'])==len(a['schedule'])==96
    files[p.relative_to(D).as_posix()]=sha(p)
 assert len(files)==48
 write(D/'PREDICTIONS.json',dict(time=time.time(),files=files,inputs=sha(D/'DATA.json'),train=sha(O/'adapt_fit.py')))
 print('locked',len(files)*18,flush=True)

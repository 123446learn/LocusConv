"""Cache normal features, validate RPE fits, freeze predictions, then dispatch scoring."""
from extension import *
import shutil,subprocess,concurrent.futures as cf
from refit import absent,ix
dest=D/'matched'
def prepare(task):
 st,c=task;name=st+'_'+c
 z,b,r=inputs(st,c)
 assert (z['node'][:,:72]==0).all() and (z['x'][:,ix]==absent()[:,None].T).all()
 u=D/(name+'_input.npz');assert sha(u)==lock['records'][name]['input']
 with np.load(u)as a:assert all(np.array_equal(z[k],a[k]) for k in a)
 shutil.copyfile(u,dest/u.name);return z
def score(task):
 st,c=task;env=dict(os.environ,TRANSFER_DIR=str(dest))
 subprocess.run([sys.executable,'-B','-c',f"from assess import process; process('{st}','{c}')"],cwd=O,env=env,check=True)
def guard(event,args):
 if event=='open'and isinstance(args[0],(str,bytes,os.PathLike)):
  f=Path(os.fsdecode(args[0]))
  if f.name.startswith(('Yn_','target_','response_')) or '5858334'in f.name or f.name=='target.npy'or f.parent.name=='evaluation':raise PermissionError(f)
if __name__=='__main__':
 configure();tasks=[(st,c)for st in sources for c in CH];sys.addaudithook(guard)
 lock=J(D/'LOCK.json')
 if not (dest/'LOCK.json').exists():
  with cf.ThreadPoolExecutor(max_workers=3)as pool:cache=dict(zip(tasks,pool.map(prepare,tasks)))
  print('normal inputs ready',len(cache),flush=True)
  start=time.time()
  while True:
   files=list(dest.glob('fold*/*.json'))
   if len(files)==81:break
   assert time.time()-start<5400
   time.sleep(4)
  time.sleep(.3)
  weights={}
  for f in files:
   a=J(f);assert a['code']==sha(O/'refit.py') and a['plan']==sha(O/'refit_plan.md')
   weights[f.with_suffix('.pt').relative_to(dest).as_posix()]=a['weights']
  nets,ch=read_models(weights,dest,arms,'cuda');assert ch==weights and len(nets)==81
  ctx={k:fold(k)[1] for k in FOLDS}
  def build(task):
   st,c=task;return apply(cache[task],nets,ctx,'cuda')
  pred={}
  with cf.ThreadPoolExecutor(max_workers=2)as pool:
   for task,rates in zip(tasks,pool.map(build,tasks)):
    name='_'.join(task)+'.npz';z=cache.pop(task)
    assert lock['predictions'][name]==sha(D/name)
    with np.load(D/name) as old:
     assert np.array_equal(old['pp'],z['pp'])
     np.savez(dest/name,pp=old['pp'],**rates,**{k:old[k] for k in old if k.startswith('Linear_')})
    pred[name]=sha(dest/name);print(name,flush=True)
  shutil.copyfile(D/'support.csv',dest/'support.csv')
  lock.update(weights=weights,predictions=pred,time=time.time(),refit=sha(O/'refit.py'),refit_plan=sha(O/'refit_plan.md'),follow=sha(Path(__file__)))
  write(dest/'LOCK.json',lock)
  del nets,z;gc.collect();torch.cuda.empty_cache()
 needed=[t for t in tasks if not(dest/'scored'/'_'.join(t)/'done.json').exists()]
 with cf.ThreadPoolExecutor(max_workers=7)as pool:list(pool.map(score,needed))
 subprocess.run([sys.executable,'-B','effects.py'],cwd=O,env=dict(os.environ,TRANSFER_DIR=str(dest)),check=True)

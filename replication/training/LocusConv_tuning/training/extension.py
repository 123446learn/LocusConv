"""Retrospective common-input transfer. Freeze 12 predictions before any target scoring."""
from pathlib import Path
import ast,os,sys,time,hashlib,gc,json
import torch,numpy as np,pandas as pd
A=Path(os.environ['DATA_HOME']);H=Path(os.environ['HISTORICAL']);D=Path(os.environ['TRANSFER_DIR'])
L=Path(os.environ['LOCUS_LEGACY']);O=Path(__file__).resolve().parent
sys.path[:0]=[str(L),str(A/'release/nipbl_matrix_v1'),str(A/'src')]
from study import configure,J,write,sha,ROOT,SEEDS,FOLDS,fold
from infer import read_models,apply
from metrics import profiles as windows
from features import FoldData
import h9_peak_profiles_v1 as prof
from linear import sample,linear_fit,raw_predict
CONFIG=A/'release/nipbl_matrix_v1/preprocessing/fold1.json'
sources={'H9':A/'reference/h9_peak_transfer_v1','PP2':H/'research2_lineage_pilot_20261123/counts','HeLa':H/'research2_hela_completion_20261122/counts'}
CH=['chr3','chr5','chr7','chr9']
arms=['Off','Profiled','BinShare','BlockTotal','BlockShape','PairTotal','Margins','Poisson','Full']
def normal_arrays(z):
 n=len(z['valid']);v=z['valid'].copy();a=np.zeros((n,n),np.float32)
 i=z['i'].astype(int);j=z['j'].astype(int);a[i,j]=z['count'];a[j,i]=z['count'];a*=np.float32(1e6/float(z['depth']))
 nn=((n+3)//4)*4;pad=np.zeros((nn,nn),np.float32);pad[:n,:n]=a*v[:,None]*v[None,:]
 coarse=pad.reshape(nn//4,4,nn//4,4).sum(axis=(1,3));np.fill_diagonal(coarse,0);del pad
 row=[];prefix=np.pad(np.cumsum(a*v[None,:],axis=1,dtype=np.float32),((0,0),(1,0)));vp=np.r_[0,np.cumsum(v)];ix=np.arange(n)
 for lo,hi in zip([2,4,10,20,40,80,200,800],[4,10,20,40,80,200,800,n]):
  l1=np.maximum(0,ix-hi+1);r1=np.maximum(0,ix-lo+1);l2=np.minimum(n,ix+lo);r2=np.minimum(n,ix+hi)
  total=prefix[ix,r1]-prefix[ix,l1]+prefix[ix,r2]-prefix[ix,l2];count=vp[r1]-vp[l1]+vp[r2]-vp[l2]
  row.append(np.log1p(total/np.maximum(count,1)))
 return dict(normal=a,valid=v,row=np.stack(row,1),coarse=coarse)
def fetch(st,c,label='normal'):
 assert st in sources and c in CH and label in ['normal','target','response','Yn']
 p=sources[st]/f'{label}_{c}.npz'
 r=J(p.with_suffix('.json'));assert sha(p)==r['sha256']
 with np.load(p)as t:g={k:t[k]for k in ['i','j','count','depth','valid','length']}
 n=len(g['valid']);i=g['i'].astype('int64');j=g['j'].astype('int64')
 key=i*n+j;assert i.min()>=0 and j.max()<n and (i<=j).all()
 assert (g['count']>=0).all()and np.all(g['count']==np.rint(g['count'])) and len(i)==r['records']
 if not (np.diff(key)>0).all():
  u=np.argsort(key);key=key[u]
  for field in ['i','j','count']:g[field]=g[field][u]
  assert np.min(np.diff(key))>0
 return g,key,r
def counts(pp,key,g):
 query=pp[:,0]*len(g['valid'])+pp[:,1]
 i=np.searchsorted(key,query).clip(max=len(key)-1)
 return np.where(key[i]==query,g['count'][i],0).astype('int64')
def inputs(st,c):
 f,key,record=fetch(st,c);a=normal_arrays(f);cfg=J(CONFIG);v=a['valid'];n=len(v)
 keep=[];rows=[]
 for b in range((n+99)//100):
  part=v[100*b:100*b+100];i,j=np.where(np.triu(part[:,None]&part[None,:],2));sel=(j-i<=38)
  pp=np.column_stack((i[sel],j[sel]));ct=counts(pp+100*b,key,f)
  status='ok';n1=n2=0
  if len(part)<100:status='partial'
  elif part.sum()<80:status='low_valid'
  elif len(pp)<2000:status='few_contacts'
  else:
   try:
    z=windows(100,pp,ct/(float(f['depth'])/1e6),part)
    n1,n2=[int((part&np.isfinite(z[w])).sum())for w in (10,20)]
    if min(n1,n2)==0:status='no_centers'
   except AssertionError:status='normal_ice'
  if status=='ok':keep.append(pp+100*b)
  rows.append(dict(study=st,chrom=c,block=b,status=status,valid=int(part.sum()),pairs=len(pp),n250=n1,n500=n2))
 pp=np.concatenate(keep);valid=v&np.isin(np.arange(n)//100,np.unique(pp[:,0]//100));ct=counts(pp,key,f)
 N=a['normal'][tuple(pp.T)].astype(float)
 assert np.allclose(N,ct*1e6/f['depth'],atol=1e-7)
 node=np.zeros((n,80),'f');node[:,72:]=a['row']
 pr=prof.compute(a['coarse'],v,c)
 d=FoldData();d.arrays={'x':a};d.node={'x':node};d.protein={'x':node[:,60:66]}
 d.e0=np.exp(np.interp(np.log1p(np.arange(n)),cfg['distance']['knots'],np.log(np.array(cfg['distance']['normal'])+1e-8))).astype('f')
 x=np.empty((len(pp),286),'f');av=pr['valid'][pp[:,0]//4]&pr['valid'][pp[:,1]//4]
 for off in range(0,len(pp),24576):
  ix=slice(off,off+24576)
  for sl,y,tag in [(slice(0,266),d.features('x',pp[ix]),'core_scaler'),(slice(266,286),prof.features(pr,pp[ix]),'profile_scaler')]:
   y-=np.asarray(cfg[tag]['mean']);y/=np.asarray(cfg[tag]['scale']);x[ix,sl]=y
 x[~av,266:]=0
 assert np.isfinite(x).all()
 return dict(pp=pp,valid=valid,N=N,counts=ct,node=node,x=x,av=av),rows,dict(length=int(f['length']),normal_sha=record['sha256'],depth=int(f['depth']),blocks=len(keep),pairs=len(pp))
def freeze():
 D.mkdir(exist_ok=True,parents=True);assert not (D/'LOCK.json').exists()
 def guard(event,args):
  if event=='open'and isinstance(args[0],(str,bytes,os.PathLike)):
   f=Path(os.fsdecode(args[0]))
   if f.name.startswith(('Yn_','target_','response_'))or '5858334'in f.name or f.name=='target.npy'or f.parent.name=='evaluation':raise PermissionError(f)
 sys.addaudithook(guard)
 configure();nets={};ctx={k:fold(k)[1]for k in FOLDS};w={}
 for directory,models in [('weights',['Off','Poisson','Full']),('poisson_weights',['Profiled','Margins']),('nested_weights',['BlockShape','PairTotal','BinShare','BlockTotal'])]:
  path=ROOT/directory;g,check=read_models(J(path/'WEIGHTS.json'),path,models,'cuda');nets.update(g);w.update(check)
 assert len(w)==len(nets)==81
 checks={};pred={};records=[]
 for st in sources:
  design={}
  for c in CH:
   name=st+'_'+c
   file=D/(name+'_rates.npz');u=D/(name+'_input.npz')
   if file.exists()and (D/(name+'.json')).exists():
    a=J(D/(name+'.json'));assert a['code']==sha(Path(__file__))and a['prediction']==sha(file)and a['input']==sha(u)
    records.extend(a['blocks']);pred[name]=a['prediction'];checks[name]=a['record']
    with np.load(u)as z:design[c]=dict(z)
    continue
   z,b,r=inputs(st,c)
   rates=apply(z,nets,ctx,'cuda')
   if st=='H9':
    with np.load(H/f'kbs_factor_h9_20261212/transfer/{c}_predictions.npz')as ref:
     assert np.array_equal(z['pp'],ref['pp'])and np.array_equal(z['valid'],ref['valid'])and np.array_equal(z['N'],ref['norm'])
     err=max(float(abs(rates[f'Full_s{s}']-np.mean([ref[f'NoTracks_s{s}_f{k}']for k in FOLDS],axis=0,dtype='d')).max())for s in SEEDS)
     print('replay',c,err,flush=True);assert err<1e-5;r['h9_max_error']=err
   design[c]={k:z[k]for k in ('pp','valid','N','counts')}
   np.savez(u,**design[c]);np.savez(file,pp=z['pp'].astype('i'),**rates)
   records.extend(b);pred[name]=sha(file);checks[name]=r
   write(D/(name+'.json'),dict(code=sha(Path(__file__)),prediction=pred[name],input=sha(u),record=r,blocks=b))
   print(name,r['blocks'],r['pairs'],flush=True)
   del z,rates;gc.collect()
  for c in CH:
   name=st+'_'+c;pp=design[c]['pp']
   train=[sample(design[k])for k in CH if k!=c]
   fits={};diag={}
   for s in SEEDS:fits[f's{s}'],diag[f's{s}']=linear_fit(train,f's{s}')
   f=D/(name+'.npz')
   with np.load(D/(name+'_rates.npz'))as z:
    np.savez(f,**dict(z),**{f'Linear_s{s}':raw_predict(design[c],fits[f's{s}'])for s in SEEDS})
   checks[name]['fit']=diag;checks[name]['input']=sha(D/(name+'_input.npz'));pred[name+'.npz']=sha(f)
   print(name,'regression',flush=True)
 pd.DataFrame(records).to_csv(D/'support.csv',index=False)
 write(D/'LOCK.json',dict(time=time.time(),weights=w,predictions=pred,records=checks,code=sha(Path(__file__)),models=arms+['Linear'],plan=sha(O/'PLAN.md'),config=sha(CONFIG),support=sha(D/'support.csv')))
if __name__=='__main__':freeze()

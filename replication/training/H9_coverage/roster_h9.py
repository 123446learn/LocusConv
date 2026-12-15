from pathlib import Path
import sys,os
O=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ['DATA_HOME'])/'reports/kbs_h9_position_20261213'))
from project import *
O=Path(__file__).resolve().parent
ROOT=Path(os.environ['TRANSFER_DIR'])
amounts=['100','200','400']
def included(c):
 labels={k:roster(k,'all') for k in HC if k!=c}
 seq=[(k,int(t[i])) for i in range(max(map(len,labels.values()))) for k,t in labels.items() if i<len(t)]
 assert len(seq)==len(set(seq))==266-len(roster(c,'all'))
 return seq
def ids(c,k,t):return [q for j,q in included(c)[:int(t)*2//5] if j==k]
def slice_file(c,k,t):
 assert k!=c and t in amounts
 return ROOT/'inputs'/f'{c}_{k}_{t}.npz'
def prepare():
 output=ROOT/'inputs';output.mkdir(exist_ok=True,parents=True)
 source=J(B/'PANEL_LOCK.json');proof=J(B/'SCORE_LOCK.json')
 files={};hist=[];r=[]
 for c in HC:
  order=included(c)
  for key in TAGS:
   f=U/c/'fit'/key/'lock.json';verify(f,proof['locks'][str(f)]);rec=J(f)
   selected=set(map(tuple,rec['roster']));assert c not in [j for j,b in selected]
   if key=='ALL':assert selected==set(order)
   if key=='Q00':assert selected==set(order[:16])
   for s,v in rec['schedule'].items():
    seen=set(map(tuple,sum(v,[])));assert len(v)==96 and seen==selected
    hist.append(dict(test=c,panel=key,seed=s,blocks=len(seen),span=2.5*len(seen),steps=len(v),pairs=rec['pairs'],counts=rec['counts']))
  for k in HC:
   if c==k:continue
   f=U/'panels'/(k+'_ALL.npz');verify(f,source['files'][str(f)])
   with np.load(f)as z:
    for t in amounts:
     b=ids(c,k,t);sel=np.isin(z['pp'][:,0]//100,b)
     assert set(np.unique(z['pp'][sel,0]//100))==set(b)
     dest=slice_file(c,k,t)
     if not dest.exists():np.savez(dest,bs=b,pp=z['pp'][sel],count=z['count'][sel])
     with np.load(dest)as d:assert np.array_equal(d['count'],z['count'][sel]) and np.array_equal(d['bs'],b) and np.array_equal(d['pp'],z['pp'][sel])
     files[dest.name]=sha(dest)
     r.extend(dict(test=c,panel=t,train=k,block=int(v))for v in b)
 pd.DataFrame(r).to_csv(ROOT/'blocks_selected.csv',index=False)
 pd.DataFrame(hist).to_csv(ROOT/'historical.csv',index=False)
 a=dict(files=files,plan=sha(O/'design.md'),source_code=sha(Path(__file__)),training_code=sha(O/'train_h9.py'),reference=sha(B/'FIT_DESIGN.json'))
 if not(ROOT/'inputs_v2.json').exists():put(ROOT/'inputs_v2.json',a)
 assert J(ROOT/'inputs_v2.json')==a;print(len(files),len(hist))
if __name__=='__main__':prepare()

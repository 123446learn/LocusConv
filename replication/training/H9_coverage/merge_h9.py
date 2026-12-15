from roster_h9 import *
import infer_stats as calc
from readout_h9 import matrices
import gc
def run():
 lock=J(ROOT/'LOCK.json')
 assert len(lock['locks'])==15
 records=[];traces=[]
 for c in HC:
  for t in amounts:
   path=ROOT/'fit'/c/t;verify(path/'lock.json',lock['locks'][c+'_'+t]);a=J(path/'lock.json')
   assert a['coverage']==sha(ROOT/'inputs_v2.json')
   assert a['end']<lock['time'] and a['exact_replay'] and all(c!=z[0]for z in a['roster'])
   assert all(set(map(tuple,sum(r,[])))==set(map(tuple,a['roster'])) for r in a['schedule'].values())
   assert all(len(r)==96 for r in a['schedule'].values())
   for name,h in [('pred',a['pred']),('weights',a['weights'])]:verify(path/(name+'.npz'),h)
   records.append({k:a[k]for k in ['chrom','panel','roster','schedule','pairs','counts','grad','ice_err','pred','weights']})
   traces.extend(a['rows'])
   f=ROOT/'scores'/f'{c}_{t}';v=J(f/'done.json');assert v['lock']==sha(ROOT/'LOCK.json')
   for k,h in v['hashes'].items():verify(f/k,h)
 assert len(traces)==360
 put(ROOT/'schedules.json',records);put(ROOT/'traces.json',traces)
 for field,basefile in [('metrics','scores'),('block_counts','counts')]:
  past=pd.read_csv(B/('metrics.csv' if field=='metrics' else 'block_counts.csv.gz'))
  if field=='metrics':
   idx=['chrom','kb','seed','model','panel']
   ref=pd.read_csv(Path(os.environ['CONTACT_STUDY'])/'summaries/context/adapt_metrics.csv')
   pd.testing.assert_frame_equal(ref.set_index(idx).sort_index(),past.set_index(idx).sort_index(),check_dtype=False)
  rows=[pd.read_csv(f/(field+'.csv.gz'))for f in sorted((ROOT/'scores').iterdir())]
  assert all(set(df)==set(past)for df in rows)
  all_data=pd.concat([past,*rows],ignore_index=True)
  all_data.to_csv(ROOT/(basefile+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
  del rows,all_data,past;gc.collect()
 c='chr3';pp,valid,normal,bs,m=matrices(c,'Z');lo=10
 assert bs[0]==0
 sel=(pp[:,0]>=lo)&(pp[:,1]<lo+80)
 y,info=ext.treatment(c,pp,valid)
 data=dict(Y=y[sel],N=normal[sel],pp=pp[sel],lo=lo,Linear=m['Linear','mean3'][sel])
 for t in ['P00','Q00','ALL']+amounts:
  path=U/c/'fit'/t if t not in amounts else ROOT/'fit'/c/t
  verify(path/'pred.npz',J(path/'lock.json')['pred'])
  with np.load(path/'pred.npz')as z:
   for name in HEADS:
    data[name+'_'+t]=np.mean([z[name+'_'+s][sel].astype('d')for s in seeds[:3]],axis=0)
 np.savez(ROOT/'plot_h9.npz',**data)
 calc.calc()
if __name__=='__main__':run()

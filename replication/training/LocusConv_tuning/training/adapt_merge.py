from adapt_data import *
import shutil,subprocess
P=D/'LocusConv_tuning';P.mkdir(exist_ok=True)
scores=[];history=[];p=J(D/'PREDICTIONS.json')
for rel,dg in p['files'].items():
 f=D/rel;assert sha(f)==dg
 q=J(f);st,c=q['name'].split('_')
 v=np.asarray(q['trace'])
 assert v.shape==(96,2,18) and np.isfinite(v).all()
 history.append(dict(study=st,chrom=c,level=q['budget'],mb=2.5*len(q['roster']),pairs=q['pairs'],count=q['counts'],maxerr=q['balance'],replay=q['zeroerr'],batch_error=max(q['proof']),weights=q['weights'],predictions=q['pred']))
 score=dict(study=st,chrom=c,level=q['budget'])
 for i,(arm,sd,k)in enumerate(q['spec']):
  scores.append(dict(**score,arm=arm,seed=sd,fold=k,first=v[0,0,i],last=v[-1,0,i],maxgrad=v[:,1,i].max(),encoder_change=q['change']['src.encoder.local.weight'][i],decoder_change=q['change']['src.decoder.0.weight'][i],head_change=q['change']['src.profile_head.0.weight'][i]))
pd.DataFrame(history).to_csv(P/'budgets.csv',index=False)
pd.DataFrame(scores).to_csv(P/'updates.csv',index=False)
for fn in ['scores.csv','blocks.csv','distances.csv.gz','events.csv.gz','errors.csv.gz']:
 vals=[]
 for st in studies:
  for c in CH:
   for root in [M/'scored',D/'scored']:
    sub=root/(st+'_'+c);r=J(sub/'done.json')
    assert sha(sub/fn)==r['files'][fn]
    df=pd.read_csv(sub/fn)
    if root.parent==M:df=df[df.model.isin(['BlockShape','Off','Linear'])]
    else:assert r['code']==sha(O/'adapt_score.py')and r['lock']==sha(D/'PREDICTIONS.json')
    vals.append(df)
 out=P/(fn if fn.endswith('gz')else fn+'.gz')
 z=pd.concat(vals,ignore_index=True)
 print(fn,z.shape,flush=True)
 z.to_csv(out,index=False,compression=dict(method='gzip',mtime=0,compresslevel=2))
shutil.copyfile((O if (O/'adapt_stats.py').is_file() else O.parent)/'adapt_stats.py',P/'adapt_stats.py')
subprocess.run([sys.executable,'-B',str(P/'adapt_stats.py')],check=True)

"""One process per held chromosome and training panel. Does not open a test treatment or other panels."""
from roster_h9 import *
from position import *
from roster_h9 import O,ROOT,ids as selected_ids
from basis import files_for
import gc,traceback
def provenance():
    return src([B/t for t in ('project.py','position.py','fitting.py','basis.py','DESIGN_ZH.md','HEADS_ZH.md','NC_LOCK.json','PANEL_LOCK.json')]+[A/'adapt.py',A/'fullfit.py'])
def freeze():
    verify_base()
    verify(A/'fullfit.py',J(A/'SHA256.json')['fullfit.py'])
    assert not (B/'FIT_DESIGN.json').exists()
    q=J(B/'PANEL_LOCK.json')
    verify(B/'NC_LOCK.json',q['nc'])
    put(B/'FIT_DESIGN.json',dict(time=time.time(),files=provenance(),head_dims=DIMS,old=OLD,tags=TAGS))
def loading(c,panel,for_fit):
    ba=U/c/'basis'/'lock.json'
    verify(ba,J(B/'NC_LOCK.json')['locks'][str(ba)])
    ctx=J(ba);pin=J(B/'PANEL_LOCK.json')
    data={}
    for j in HC:
        if not for_fit and j!=c:continue
        pp,v,bs,N,T,_=base(j)
        n=len(pp);sel=np.arange(n)
        if j!=c:
            f=slice_file(c,j,panel);verify(f,J(ROOT/'inputs_v2.json')['files'][f.name])
            with np.load(f) as z:
                ids=z['bs']
                assert np.array_equal(ids,selected_ids(c,j,panel)) and np.issubdtype(z['count'].dtype,np.integer)
                sel=np.flatnonzero(np.isin(pp[:,0]//100,ids))
                assert np.array_equal(pp[sel],z['pp'])
                y=z['count']/N1
        arr=[]
        for f in files_for(c,j):
            verify(f,ctx['files'][str(f)])
            mm=np.load(f,mmap_mode='r')
            assert len(mm)==len(pp)
            arr.append(gv(mm[sel]))
            del mm
        ij=pp[sel]
        data[j]=a=SimpleNamespace(c=j,pp=pp,val=v,ids=sel,d=ij[:,1]-ij[:,0],bindex=ij[:,0]//100,bank=arr)
        if j!=c:a.y=y
    return data,ctx['columns']
def input_seed(ds,i,layout):
    return vars_from(torch.cat([a.bank[0] for a in ds]),torch.cat([a.bank[i+1] for a in ds]),layout)
def predict(dst,i,layout,weights):
    out={};v=input_seed([dst],i,layout)
    with torch.no_grad():
        for name in HEADS:
            pred=outcome(v,gv(dst.d,torch.long),name,gv(weights[name]))
            y=pred.cpu().numpy()
            assert np.isfinite(y).all() and y.min()>0
            out[name]=y
    return out
def fit(c,panel):
    start=time.time();assert c in HC and panel in amounts
    pin=J(B/'FIT_DESIGN.json');assert provenance()==pin['files'] and start>pin['time']
    assert pin['head_dims']==DIMS and J(B/'PANEL_LOCK.json')['time']>J(B/'NC_LOCK.json')['time']
    dest=ROOT/'fit'/c/panel
    control=J(ROOT/'inputs_v2.json')
    assert control['plan']==sha(O/'design.md')and control['training_code']==sha(Path(__file__)) and control['reference']==sha(B/'FIT_DESIGN.json')
    if (dest/'lock.json').exists():
        q=J(dest/'lock.json');assert q['protocol']==sha(B/'FIT_DESIGN.json')
        verify(dest/'weights.npz',q['weights']);verify(dest/'pred.npz',q['pred'])
        print('Already locked',c,panel,flush=True);return
    dest.mkdir(exist_ok=True,parents=True)
    train_files={slice_file(c,j,panel)for j in HC if j!=c}
    allow=[H/'H9_normal_blocks.csv',dest/'weights.npz',dest/'pred.npz']+list(train_files)+[D/'base'/f'{j}.npz' for j in HC]
    log=guarded(allow+[p for j in HC for p in files_for(c,j)])
    data,layout=loading(c,panel,True)
    ds=[a for j,a in data.items() if j!=c];test=data[c];t=pack(ds)
    assert not hasattr(test,'y') and len(t.blocks)==int(panel)*2//5
    versions=adapt if panel in ('P00','Q00') else fullfit
    preds={};params={};train=[];errors={};schedules={}
    for i,s in enumerate(seeds[:3]):
        seed=int(s[1:]);batches,order=versions.schedule(ds,t,96,20261212+seed)
        schedules[s]=[[(ds[k].c,int(z)) for k,z in row] for row in order]
        tr=input_seed(ds,i,layout)
        w={};stats=[]
        for name in HEADS[:2]:
            w[name],record=legacy(tr,t.d,batches,name)
            stats.append(record)
        est,info,errors[s]=structured(tr,t.d,batches)
        w.update(est);stats.extend(info)
        for row in stats:train.append(dict(chrom=c,panel=panel,seed=s,steps=96,**row))
        pred=predict(test,i,layout,w)
        for k in HEADS:
            assert w[k].shape==(DIMS[k],) and np.isfinite(w[k]).all()
            params[k+'_'+s]=w[k]
            preds[k+'_'+s]=pred[k]
        print(c,panel,s,len(t.y),round(time.time()-start,2),flush=True)
        del batches,tr;gc.collect()
    assert len(train)==len(params)==len(preds)==24
    f=dest/'weights.npz';np.savez(f,**params)
    with np.load(f) as z:
        for i,s in enumerate(seeds[:3]):
            w={n:z[n+'_'+s] for n in HEADS}
            replay=predict(test,i,layout,w)
            assert all(np.array_equal(replay[k],preds[k+'_'+s]) for k in HEADS)
    pf=dest/'pred.npz';np.savez(pf,**preds)
    assert {Path(p) for p in log if Path(p).parent==ROOT/'inputs'}==train_files
    assert all(np.isfinite(z).all() for z in preds.values())
    sparse=[(ds[i].c,int(j)) for i,j in sorted(fullfit.reference_blocks)]
    put(dest/'lock.json',dict(coverage=sha(ROOT/'inputs_v2.json'),protocol=sha(B/'FIT_DESIGN.json'),chrom=c,panel=panel,start=start,end=time.time(),weights=sha(f),pred=sha(pf),rows=train,grad=errors,access=sorted(log),roster=[(ds[j].c,int(k)) for j,k in t.blocks],schedule=schedules,pairs=len(t.y),counts=int(np.rint(float(t.y.sum())*N1)),sparse=sparse,ice_err=max(e[1] for e in fullfit.errors),exact_replay=True))
if __name__=='__main__':fit(sys.argv[1],sys.argv[2])

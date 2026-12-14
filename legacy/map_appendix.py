"""Prepare compact snapshots of the two fixed display windows. No smoothing."""
from charting import *
from figures import maps
import argparse

def snapshots(out,extra):
    from evaluate import balance
    out.mkdir(exist_ok=True,parents=True)
    for st,ch,lo in [('RPE','chr1',110),('H9','chr3',10)]:
        nm=st+'_'+ch
        with np.load(ROOT/'data/inputs'/(nm+'.npz')) as z:
            valid=z['valid'];ij=z['pp'].astype('int64')
        keep=(ij[:,0]>=lo)&(ij[:,1]<lo+80)
        blocks=np.unique(ij[:,0]//100)
        data={}
        for folder in (ROOT/'all_results',ROOT/'pool_results',extra):
            with np.load(folder/nm/'average_maps.npz') as z:
                assert np.array_equal(ij,z['pp'])
                for k in z.files:
                    v=z[k]
                    if len(v)==len(ij):
                        if k in ('N','Y'):
                            u=balance(st,ij,valid,blocks,v)[keep]
                            data['Balanced_'+k]=u
                        v=v[keep]
                    if k in data:assert np.array_equal(v,data[k],equal_nan=True),k
                    data[k]=v
        assert all(u in data for u in ['UnitWeight','GeoOff','PreFull','Poisson','Profiled'])
        np.savez_compressed(out/(nm+'.npz'),**data)

def lookup(st,pre=False):
    c,lo=('chr1',110) if st=='RPE' else ('chr3',10)
    nm=st+'_'+c
    with np.load(LOCAL/'maps'/(nm+'.npz')) as a:
        z={k:a[k] for k in a.files}
    hi=lo+80;sel=np.ones(len(z['pp']),bool)
    if pre:
        z['N']=z['Balanced_N'];z['Y']=z['Balanced_Y']
        sel=np.isfinite(z['N'])&np.isfinite(z['Y'])
        print(st,'finite displayed pairs',sel.sum(),len(sel))
    z.update(study=st,c=c,lo=lo,hi=hi,pos=(np.arange(lo,hi)+.5)*.025,sl=slice(lo,hi),
             sel=sel,limits=(lo*.025,hi*.025),high=np.percentile(np.log1p(z['N'][sel]),98))
    return z

def extra_maps():
    maps({'GeoOff':'Structure only','GeoFull':'Joint NB','GeoMSE':'Squared error'},'Figure_S10',False,sample=lookup)
    maps({'GeoProfiled':'Pair term','GeoMargins':'Margin term','GeoPoisson':'Joint Poisson'},'Figure_S11',False,sample=lookup)
    for ix,keys in enumerate([{'PreOff':'Structure only','PreFull':'Joint NB','PreMSE':'Squared error'},
                          {'PreProfiled':'Pair term','PreMargins':'Margin term','PrePoisson':'Joint Poisson'}]):
        maps(keys,'Figure_S'+str(12+ix),False,sample=lambda x:lookup(x,True),scale='ln(1 + balanced)',fmt='%.3f')
    maps({'PoisQ':'Poisson projection','UnitRaw':'Unit margins','UnitWeight':'Weighted unit margins'},
        'Figure_S14',False,sample=lookup)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--extra',type=Path,default=ROOT/'objective_results')
    a=p.parse_args()
    if a.prepare:snapshots(LOCAL/'maps',a.extra)
    extra_maps()

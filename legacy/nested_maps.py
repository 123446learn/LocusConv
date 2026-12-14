"""Matched views of the three nested terms in the original fixed genomic windows."""
from charting import *
from figures import maps
from map_appendix import lookup
import argparse
arms=['BinShare','BlockTotal','BlockShape','PairTotal']
def add_windows(folder):
    for st in ['RPE','H9']:
        old=lookup(st)
        c=old['c']
        z={}
        with np.load(folder/(st+'_'+c)/'average_maps.npz',allow_pickle=False) as data:
            keep=(data['pp'][:,0]>=old['lo'])&(data['pp'][:,1]<old['hi'])
            for key in ['N','Y','pp']:
                assert np.array_equal(data[key][keep],old[key],equal_nan=True)
            for key in ['N_10','Y_10']:
                assert np.array_equal(data[key],old[key],equal_nan=True)
            for name in arms:
                z[name]=data[name][keep];z[name+'_10']=data[name+'_10']
        np.savez_compressed(LOCAL/'maps'/('parts_'+st+'_'+c+'.npz'),**z)
def combined(st):
    z=lookup(st)
    with np.load(LOCAL/'maps'/('parts_'+st+'_'+z['c']+'.npz'),allow_pickle=False) as data:
        for name in data.files:z[name]=data[name]
    return z
def plot():
    maps({'Profiled':'Pair pattern','BinShare':'Bin shares','BlockTotal':'Block total'},
         'Figure_S15',False,sample=combined)
    maps({'BlockShape':'Pattern + shares','PairTotal':'Pattern + total','Margins':'Shares + total'},
         'Figure_S16',False,sample=combined)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',type=Path)
    a=p.parse_args()
    if a.prepare:add_windows(a.prepare)
    plot()

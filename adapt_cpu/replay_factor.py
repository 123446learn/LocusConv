"""Standalone replay for the full H9 factorial. All input files are numeric and local."""
from pathlib import Path
import numpy as np,argparse
import replay_adapter as ra
PRIMARY={('Self','None',True):'Local',('Self','Source',True):'Transfer',('Self','Raw',True):'RawSource',
         ('Self','Mirror',True):'Mirror',('Self','Source',False):'NoPosition',('Linear','None',True):'LinearLocal'}
CELLS={}
for pr in ['Linear','Self']:
    for src in ['None','Raw','Source','Mirror']:
        for flag in [True,False]:
            key=(pr,src,flag)
            CELLS[PRIMARY.get(key,('Lin' if pr=='Linear' else 'Cnn')+src+('On' if flag else 'Off'))]=key
def matrix(z,s,fs,m):
    pr,b,on=CELLS[m];f,g,logd=fs
    pieces=[f['N'],f[pr]]
    if b!='None':pieces.append(f[b])
    if on:
        h=[g['N'],g[pr]]
        if b!='None':h.extend([g[b],g[b]/(1.+np.abs(g['N']-g[pr]))])
        pos=np.column_stack(h)
        pieces.extend([pos,pos*logd])
    return z[pr+'_'+s].astype('f'),np.column_stack(pieces)
def inputs(root,c,processed):
    assert c in ['chr3','chr5','chr7','chr9','chr21']
    if processed:
        import replay_source as rs
        return rs.upstream(root,c)
    with np.load(root/(c+'.npz'),allow_pickle=False) as f:return dict(f)
def predictions(root,c,z,methods,panels):
    theta={}
    for suffix in ['_coefficients.npz','_factor.npz']:
        with np.load(root/(c+suffix),allow_pickle=False) as f:
            assert not set(f.files).intersection(theta)
            theta.update(dict(f))
    for s in ra.SEEDS:
        fs=ra.all_features(z,s)
        for m in methods:
            base,X=matrix(z,s,fs,m)
            if m in PRIMARY.values():
                u,h=ra.feature_matrix(z,s,fs,m)
                assert np.array_equal(base,u) and np.array_equal(X,h)
                del u,h
            for t in panels:
                w=theta[t+'_'+m+'_'+s]
                pred=base*np.exp(np.clip(X@w,-4,4))
                assert np.isfinite(pred).all() and np.all(pred>0)
                yield s,m,t,pred
            del X
        del fs
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--chrom',choices=['chr3','chr5','chr7','chr9','chr21'],default='chr21')
    p.add_argument('--panel',choices=ra.PANELS,default='P00')
    p.add_argument('--method',choices=list(CELLS),default='LinSourceOn')
    p.add_argument('--processed',action='store_true',help='Recompute upstream features and predictions from processed normal inputs using PyTorch.')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    z=inputs(a.directory,a.chrom,a.processed)
    out={s:y for s,_,_,y in predictions(a.directory,a.chrom,z,[a.method],[a.panel])}
    out['mean3']=np.mean([out[s] for s in ra.SEEDS],axis=0,dtype='d')
    out['pp']=z['pp']
    if a.output is not None:
        with a.output.open('xb') as f:np.savez_compressed(f,**out)
    print(a.chrom,a.panel,a.method,CELLS[a.method],len(out['pp']),'native pairs, average CPM',out['mean3'].mean())
if __name__=='__main__':main()

"""Portable CPU replayer for frozen H9 matrix heads. Requires only NumPy and SciPy.

Input files are 25 kb upper triangles with normal-state features and cached outputs
of frozen upstream models. No treatment measurements or training programs required.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.sparse import coo_matrix
from scipy.ndimage import uniform_filter

PANELS=[f'P{i:02d}' for i in range(12)]+[f'Q{i:02d}' for i in range(3)]+['ALL']
METHODS=['Transfer','Local','LinearLocal','Spatial','Neighbors','Mirror','NoPosition','RawSource']
SEEDS=['s7','s17','s29']

def ice(n,pairs,values,valid):
    # 每幅图仅由自己的值求权重，绝不借用目标权重来改变预测。
    i,j=pairs.T;values=np.asarray(values,np.float64)
    assert np.isfinite(values).all() and (values>=0).all()
    a=coo_matrix((np.r_[values,values],(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
    marginal=np.asarray(a.sum(1)).ravel();ok=valid&(marginal>0)
    # 只做各图自身的标量预缩放，使cooler的绝对方差阈值具有一致尺度。
    scale=float(marginal[ok].mean());a=a/scale;b=ok.astype(float)
    # 带状矩阵的全幅对称更新可能振荡；固定阻尼初始化，不访问其他图。
    for _ in range(100):
        marg=b*(a@b);marg[marg==0]=1;b/=np.sqrt(marg)
    for step in range(1000):
        marg=b*(a@b);nz=marg[marg!=0];mean=nz.mean();var=nz.var()
        relative=marg/mean;relative[relative==0]=1;b/=relative
        if var<1e-5:break
    assert var<1e-5,('ICE failed convergence',step,var)
    b[~ok]=np.nan;b/=np.sqrt(mean*scale)
    y=values*b[i]*b[j]
    after=np.nan_to_num(b)*(a*scale@np.nan_to_num(b));nz=after[ok]
    return y,b,dict(iterations=step+1,variance=float(var),relative_row_sd=float(nz.std()/nz.mean()),
                   own_scalar_prescale=scale,finite_bins=int(ok.sum()),converged=True)

def diamond(n,pairs,values,w):
    # Independent of model and observations; sparse upper-band representation.
    total=np.zeros(n);number=np.zeros(n);i,j=pairs.T;d=j-i
    for a in range(w):
        keep=(d-a>=0)&(d-a<w)&(i+a<n)&np.isfinite(values)
        centers=i[keep]+a
        total+=np.bincount(centers,weights=values[keep],minlength=n)
        number+=np.bincount(centers,minlength=n)
    theoretical=w*w-3
    good=(number>=.66*theoretical)&(np.arange(n)>=w-1)&(np.arange(n)<n-w+1)
    v=np.divide(total,number,out=np.full(n,np.nan),where=number>0)
    good&=v>0;v[~good]=np.nan
    med=np.nanmedian(v)
    return np.log2(v/med),number

def profiles(n,pp,v,valid,ws=(10,20)):
    a,_,info=ice(n,pp,v,valid);assert info['converged']
    out={}
    for w in ws:
        idx=np.arange(n)%100
        out[w]=np.where((idx>=w)&(idx<100-w),diamond(n,pp,a,w)[0],np.nan)
    return out

def blockprofiles(pp,v,bs,x):
    z={w:np.full(len(v),np.nan) for w in (10,20)};fail=[]
    for block in bs:
        start=100*block;ix=pp[:,0]//100==block;sl=slice(start,start+100)
        try:a=profiles(100,pp[ix]-start,x[ix],v[sl])
        except AssertionError as e:
            if 'ICE failed' not in str(e):raise
            fail.append(int(block));continue
        for w in z:z[w][sl]=a[w]
    return z,fail

def average(x,d):
    return np.bincount(d,x,minlength=39)/np.maximum(np.bincount(d,minlength=39),1)

def anchored(pp,x):
    d=pp[:,1]-pp[:,0];return x/average(x,d)[d]

def channels(pp,N,M):
    d=pp[:,1]-pp[:,0];r=anchored(pp,N)
    i,j=pp.T%100;t,bi=np.unique(pp[:,0]//100,return_inverse=True)
    z=[np.ones(len(pp)),np.log((r+1)/2)]
    def build(x):
        p=np.zeros((len(t),100,100));mask=np.zeros_like(p)
        p[bi,i,j]=p[bi,j,i]=x;mask[bi,i,j]=mask[bi,j,i]=1
        out=[]
        for a,b in [(1,5),(1,15),(3,3),(7,7),(15,15)]:
            num=uniform_filter(p,size=(1,a,b),mode='constant')
            den=uniform_filter(mask,size=(1,a,b),mode='constant')
            f=num/np.maximum(den,1e-8)
            u=f[bi,i,j];w=f[bi,j,i]
            out.append(np.log((.5*(u+w)+.25)/1.25))
            if a==1:out.append(abs(np.log((u+.25)/(w+.25))))
        return np.stack(out,1)
    x=build(r);base=np.c_[*z,x]
    md=anchored(pp,M);extra=np.c_[np.log(md),build(md)]
    u=np.log(d/10)
    feat=lambda a:np.clip(np.c_[a,u[:,None]*a,(u[:,None]**2-.5)*a],-4,4).astype('f')
    return feat(base),feat(extra)

def gate_map(pp,v,bs,x):
    # Native official readout. No information from the treated map or fitted scales.
    z,bad=blockprofiles(pp,v,bs,x)
    assert not bad,bad
    i,j=pp.T
    g=[]
    for w in (10,20):
        a=np.maximum(i,j-w+1);b=np.minimum(i+w-1,j)
        ok=v&np.isfinite(z[w])
        slope=np.zeros(len(v))
        good=ok[:-1]&ok[1:]
        slope[1:]=np.where(good,np.diff(z[w]),0)
        # For a<=b, this contact augments D_a-D_(a-1) and subtracts from D_(b+1)-D_b.
        h=np.where(a<=b,(slope[a]-np.r_[slope,0.][b+1])/.2,0.)
        g.append(h.clip(-3,3))
    return np.column_stack(g).astype('f')

def mirror(pp,x):
    # Reverse the rank of contacts in each (block, exact distance) group. In a complete block
    # this reflects the matrix across the anti-diagonal. It never fills holes.
    key=(pp[:,0]//100)*100+pp[:,1]-pp[:,0];ix=np.argsort(key,kind='stable')
    steps=np.r_[0,np.flatnonzero(np.diff(key[ix])!=0)+1,len(ix)]
    start=np.repeat(steps[:-1]+steps[1:]-1,np.diff(steps))
    partner=np.empty(len(ix),np.int64);partner[ix]=ix[start-np.arange(len(ix))]
    assert np.array_equal(key[partner],key) and np.array_equal(partner[partner],np.arange(len(ix)))
    return x[partner],np.mean(partner!=np.arange(len(ix)))

def calibrated(x,d,N):
    return x*average(N,d)[d]/average(x,d)[d]


def all_features(record,s):
    pp=record['pp'];N=record['N'];d=pp[:,1]-pp[:,0]
    v=record['valid'];bs=record['blocks']
    u=record['Self_'+s];linear=record['Linear_'+s];M=record['Mixed_'+s];reb=record['Rebuilt_'+s]
    h,r=channels(pp,N,M)
    f={'N':h,'Raw':r}
    slopes={'N':gate_map(pp,v,bs,N)}
    for k,x in [('Self',u),('Linear',linear),('Source',reb),('Mirror',mirror(pp,reb)[0]),('Raw',M)]:
        if k!='Raw':f[k]=channels(pp,N,x)[1]
        slopes[k]=gate_map(pp,v,bs,calibrated(x,d,N))
    return f,slopes,np.log(d.astype('f')[:,None]/10.)
def feature_matrix(record,s,fs,method):
    f,g,logd=fs
    if method in ['Spatial','Neighbors']:
        return record['Template'].astype('f'),f['N'] if method=='Neighbors' else np.c_[f['N'],f['Raw']]
    prior='Linear' if method=='LinearLocal' else 'Self'
    branch={'RawSource':'Raw','Transfer':'Source','Mirror':'Mirror','NoPosition':'Source'}.get(method)
    pieces=[f['N'],f[prior]]
    if branch:pieces.append(f[branch])
    if method!='NoPosition':
        parts=[g['N'],g[prior]]
        if branch:parts.extend([g[branch],g[branch]/(1.+np.abs(g['N']-g[prior]))])
        pos=np.column_stack(parts)
        pieces.extend([pos,pos*logd])
    return record[prior+'_'+s].astype('f'),np.column_stack(pieces)
def replay(directory,chrom,panels,methods):
    assert chrom in ['chr3','chr5','chr7','chr9','chr21']
    root=Path(directory)
    with np.load(root/(chrom+'.npz'),allow_pickle=False) as z:
        record=dict(z)
    with np.load(root/(chrom+'_coefficients.npz'),allow_pickle=False) as z:
        theta=dict(z)
    for s in SEEDS:
        fs=all_features(record,s)
        for m in methods:
            assert m in METHODS
            t,phi=feature_matrix(record,s,fs,m)
            for panel in panels:
                assert panel in PANELS
                beta=theta[panel+'_'+m+'_'+s]
                pred=t*np.exp(np.clip(phi@beta,-4,4))
                assert pred.shape==(len(record['pp']),) and pred.min()>0 and np.isfinite(pred).all()
                yield s,m,panel,pred
            del phi
        del fs
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--chrom',default='chr21')
    p.add_argument('--panel',choices=PANELS,default='P00')
    p.add_argument('--method',choices=METHODS,default='Transfer')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    z={s:y for s,_,_,y in replay(a.directory,a.chrom,[a.panel],[a.method])}
    z['mean3']=np.mean([z[s] for s in SEEDS],axis=0,dtype='d')
    with np.load(a.directory/(a.chrom+'.npz')) as f:z['pp']=f['pp']
    if a.output is not None:
        with a.output.open('xb') as f:np.savez_compressed(f,**z)
    print(a.chrom,a.panel,a.method,len(z['pp']),'native pairs, average CPM',z['mean3'].mean())
if __name__=='__main__':main()

import numpy as np
from scipy.linalg import eigh
def features(z,ij):
    i,j=(ij//4).T;a=z['embedding'][i];b=z['embedding'][j];good=z['valid'][i]&z['valid'][j]
    dot=(a*b).sum(1);norm=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    sd=z['row_sd'];mu=z['row_mean']
    x=np.column_stack([a*b,abs(a-b),abs(a+b),dot,dot/np.maximum(norm,1e-12),good,
        z['pearson'][i,j],z['residual_cosine'][i,j],z['shared_fraction'][i,j],
        sd[i]+sd[j],abs(sd[i]-sd[j]),mu[i]+mu[j],abs(mu[i]-mu[j]),sd[i]*sd[j]])
    x[~good]=0
    assert x.shape==(len(ij),20) and np.isfinite(x).all()
    return x.astype(np.float32)

def compute(coarse,valid25,c):
    v=valid25.copy();n=(len(v)+3)//4;pad=np.zeros(n*4,bool);pad[:len(v)]=v
    valid=pad.reshape(n,4).all(1);a=coarse.astype(np.float64)
    d=abs(np.arange(n)[:,None]-np.arange(n)[None,:]);a[(d<2)|(~valid[:,None])|(~valid[None,:])]=0
    valid&=a.sum(1)>0;a[~valid]=0;a[:,~valid]=0
    # Symmetric damped matrix balancing, computed on this normal chromosome only.
    w=valid.astype(float);err=None
    for it in range(500):
        margin=w*(a@w);target=np.mean(margin[valid]);err=float(np.max(abs(margin[valid]/target-1)))
        if err<1e-3:break
        w[valid]*=np.sqrt(target/np.maximum(margin[valid],1e-30));w[valid]/=np.exp(np.mean(np.log(w[valid])))
    assert err<1e-3,(c,'balancing did not converge',err)
    balanced=a*w[:,None]*w[None,:];sums=np.bincount(d.ravel(),weights=balanced.ravel(),minlength=n)
    mask=valid[:,None]&valid[None,:];counts=np.bincount(d[mask],minlength=n)
    edges=np.unique(np.r_[2,np.round(np.geomspace(2,n,65)).astype(int),n]);cent=[];rate=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        if counts[lo:hi].sum()>0 and sums[lo:hi].sum()>0:
            cent.append((lo+hi-1)/2);rate.append(sums[lo:hi].sum()/counts[lo:hi].sum())
    expected=np.exp(np.interp(np.log1p(np.arange(n)),np.log1p(cent),np.log(rate)))
    # At least 2Mb from each endpoint. Zeros are observed zeros; missing cells excluded.
    m=mask&(d>=20);q=np.where(m,np.log1p(np.minimum(balanced/expected[d],5)),0)
    count=m.sum(1);mu=q.sum(1)/np.maximum(count,1);var=(q*q).sum(1)/np.maximum(count,1)-mu*mu
    sd=np.sqrt(np.maximum(var,0));valid&=(count>=100)&(sd>1e-8)
    z=np.where(m,(q-mu[:,None])/np.maximum(sd[:,None],1e-8),0);z[~valid]=0
    z/=np.sqrt(np.maximum(count,1))[:,None]
    gram=z@z.T;ids=np.flatnonzero(valid);sub=gram[np.ix_(ids,ids)]
    vals,vec=eigh(sub,subset_by_index=[len(ids)-3,len(ids)-1],driver='evr');vals=vals[::-1];vec=vec[:,::-1]
    assert (vals>0).all();embed=np.zeros((n,3));embed[ids]=vec*np.sqrt(vals)
    residual=gram-embed@embed.T;rn=np.sqrt(np.maximum(np.diag(residual),0))
    residual_cos=np.clip(residual/np.maximum(rn[:,None]*rn[None,:],1e-12),-1,1)
    # Pairwise Pearson on the same distant third bins, not zero-filled missing entries.
    mf=m.astype(float);shared=mf@mf.T;s=q@mf.T;ss=(q*q)@mf.T;cross=q@q.T
    covariance=cross-s*s.T/np.maximum(shared,1);variance=np.maximum(ss-s*s/np.maximum(shared,1),0)
    den=np.sqrt(variance*variance.T);pearson=np.clip(covariance/np.maximum(den,1e-12),-1,1)
    good=valid[:,None]&valid[None,:]&(shared>=100)&(den>1e-10)
    pearson[~good]=0;residual_cos[~good]=0
    embed/=np.sqrt(vals.sum()/len(ids))
    result=dict(embedding=embed.astype(np.float32),valid=valid,pearson=pearson.astype(np.float32),residual_cosine=residual_cos.astype(np.float32),shared_fraction=(shared/max(int(valid.sum()),1)).astype(np.float32),row_sd=sd.astype(np.float32),row_mean=mu.astype(np.float32),eigenvalues=vals,balancing_weight=w,expected=expected)
    return result

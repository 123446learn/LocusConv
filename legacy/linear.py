"""Normal-only log-linear count reconstruction. No perturbation labels are used."""
from types import SimpleNamespace
from pathlib import Path
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
import numpy as np

def average(x,d):
    return np.bincount(d,x,minlength=39)/np.maximum(np.bincount(d,minlength=39),1)

def linear_features(a,ct,r):
    d=a.d
    mu=average(ct/r,d)[d].clip(.015)
    x=ct/r/mu;i0,i,j=a.ids
    t=np.zeros((len(a.bs),100,100));m=t.copy()
    t[i0,i,j]=t[i0,j,i]=x;m[i0,i,j]=m[i0,j,i]=1
    base=[np.ones(len(x)),np.log((x+1)/2)]
    for iw,jw in [(1,5),(1,15),(3,3),(7,7),(15,15)]:
        num=uniform_filter(t,(1,iw,jw),mode='constant')
        den=uniform_filter(m,(1,iw,jw),mode='constant')
        sm=num/np.maximum(den,1.e-9)
        left=sm[i0,i,j];right=sm[i0,j,i]
        base.append(np.log((.5*(left+right)+.25)/1.25))
        if iw==1:base.append(abs(np.log((left+.25)/(right+.25))))
    h=np.stack(base,axis=1);u=np.log(d[:,None]/10.)
    return np.clip(np.c_[h,u*h,(u*u-.5)*h],-4,4).astype('f'),mu

def linear_fit(ds,s):
    # Two deterministic binomial draws per chromosome, equal expected cost per pair per draw.
    seed=int(s[1:]);rng=np.random.default_rng(78440+seed)
    X=[];Y=[];MU=[]
    for r in [.70,.85]:
        for a in ds:
            inp=rng.binomial(a.ct,r)
            x,mu=linear_features(a,inp,r);X.append(x)
            MU.append(mu);Y.append((a.ct-inp)/(1-r))
    X=np.vstack(X);y=np.concatenate(Y).astype('f');mu=np.concatenate(MU).astype('f');w=1/np.sqrt(mu+.25)
    def loss(p):
        f=X@p.astype('f')
        m=np.exp(f.clip(-7,7))*mu
        grad=X.T@(w*(m-y)*(np.abs(f)<7))
        return (w*(m-y*f.clip(-7,7))).mean(dtype='d')+.002*(p@p),grad.astype('d')/len(y)+.004*p
    q=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=250,ftol=1e-9,gtol=1.e-5,maxls=50))
    assert np.isfinite(q.x).all() and (q.success or np.linalg.norm(q.jac)<1e-3),(q.message,q.jac)
    return q.x,dict(steps=q.nit,grad=float(np.linalg.norm(q.jac)),loss=q.fun,message=q.message)

def align(x,d,level):
    assert np.isfinite(x).all() and (x>0).all()
    return x/average(x,d)[d]*level

def linear_infer(a,p,ct,r):
    x,mu=linear_features(a,ct,r)
    return align(np.exp((x@p).clip(-7,7)),a.d,mu)

def sample(data):
    i,j=data['pp'].astype(np.int64).T
    blocks=np.unique(i//100)
    return SimpleNamespace(d=j-i,ids=(np.searchsorted(blocks,i//100),i%100,j%100),bs=blocks,
                           ct=data['counts'],norm=data['N'])
def raw_predict(data,parameters):
    a=sample(data)
    return align(linear_infer(a,parameters,a.ct,1.),a.d,average(a.norm,a.d)[a.d])
def rpe_fit(directory):
    data=[]
    for c in ['chr4','chr11']:
        with np.load(Path(directory)/('RPE_'+c+'.npz')) as f:
            data.append(sample(f))
    return {f's{k}':linear_fit(data,f's{k}') for k in [7,17,29]}

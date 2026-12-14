"""Poisson projections on a finite graph.

The inputs y and m are supported observations and strictly positive expected masses.
An edge has two distinct endpoints. For a directed table, use a disjoint copy of
the vertices for destinations. This example uses dense arrays for small graphs.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class Result:
    fitted:np.ndarray
    total_matched:np.ndarray
    terms:np.ndarray
    derivatives:np.ndarray
    loss:float
    rank:int
    residual:float
    steps:int

def incidence(edges):
    e=np.asarray(edges)
    if e.ndim!=2 or e.shape[1]!=2 or not len(e) or not np.issubdtype(e.dtype,np.integer) or e.min()<0 or np.any(e[:,0]==e[:,1]):
        raise ValueError('Nonnegative integer vertex pairs with distinct ends are required')
    nodes,inv=np.unique(e.ravel(),return_inverse=True)
    a=np.zeros((len(e),len(nodes)),dtype=np.float64)
    a[np.arange(len(e))[:,None],inv.reshape(len(e),2)]=1
    return a

def rectangular(i,j):
    return incidence([(r,i+c) for r in range(i) for c in range(j)])

def divergence(x,m):
    """Unnormalized divergence D(x || m), with the continuous value at x = 0."""
    x=np.asarray(x,dtype=np.float64)
    m=np.asarray(m,dtype=np.float64)
    if x.shape!=m.shape or not np.isfinite(x).all() or not np.isfinite(m).all() or (m<=0).any() or (x<0).any():raise ValueError('domain')
    q=x>0
    z=m-x
    z[q]+=x[q]*(np.log(x[q])-np.log(m[q]))
    return float(np.sum(z,dtype=np.float64))

def assert_interior(y,a):
    """Optional certificate. Maximize a common lower bound on each fitted edge.
    The tolerance applies to proportions. Small optima are treated as unresolved.
    """
    from scipy.optimize import linprog
    y=np.asarray(y,float)
    if y.sum()<=0:raise ValueError('empty total')
    p=len(y);f=np.r_[np.zeros(p),-1.]
    result=linprog(f,A_ub=np.column_stack((-np.eye(p),np.ones(p))),b_ub=np.zeros(p),
                   A_eq=np.column_stack((a.T,np.zeros(a.shape[1]))),b_eq=a.T@(y/y.sum()),bounds=(0,None),method='highs')
    if not result.success or result.x[-1]<=1e-10:
        raise ValueError('positive feasibility not certified on this support')
    return float(result.x[-1])

class Design:
    def __init__(self,a):
        self.a=np.array(a,dtype=np.float64)
        if self.a.ndim!=2 or (self.a.sum(axis=1)!=2).any() or not np.isin(self.a,[0.,1.]).all():
            raise ValueError('binary unsigned incidence with two ends per edge required')
        l,s,_=np.linalg.svd(self.a,full_matrices=False)
        self.rank=int((s>max(self.a.shape)*np.finfo(float).eps*s[0]).sum())
        self.q=l[:,:self.rank]
    def hessian(self,u):
        d=self.q*np.asarray(u,dtype=float)[:,None]
        return np.diag(u)-d@np.linalg.solve(self.q.T@d,d.T)
    def split(self,y,m,*,check=False,tol=4e-14,limit=200):
        """A positive realization of the observed margins must exist.
        If this is unknown use check=True (requires SciPy). The relative residual
        divides by total observed mass, not by the smallest margin.
        """
        y=np.asarray(y,dtype=np.float64).reshape(-1)
        m=np.asarray(m,dtype=np.float64).reshape(-1)
        if len(m)!=len(self.a) or len(y)!=len(m) or (y<0).any() or (m<=0).any() or not np.isfinite(m).all() or not np.isfinite(y).all():
            raise ValueError('check support and mass')
        total=float(y.sum())
        if total<=0:raise ValueError('empty total')
        if check:assert_interior(y,self.a)
        v=m*(total/m.sum())
        q=self.q
        # Use an orthonormal basis of the endpoint space. This also removes
        # redundant offsets for bipartite or disconnected supports.
        logv=np.log(v);t=np.zeros(self.rank)
        for i in range(limit):
            u=np.exp(logv+q@t)
            res=np.max(np.abs(self.a.T@(u-y)))/total
            if res<tol:break
            g=q.T@(u-y)
            h=q.T@(q*u[:,None])
            dt=np.linalg.solve(h,g)
            edge=q@dt
            step=1.
            # Stable Newton decrement, evaluated as the exact change in objective.
            for _ in range(80):
                with np.errstate(over='ignore',invalid='ignore'):
                    move=-step*edge
                    diff=np.sum(u*(np.expm1(move)-move)+(u-y)*move)
                if np.isfinite(diff) and diff <= -1e-4*step*np.dot(g,dt):
                    break
                step*=.5
            else:raise ArithmeticError('line search')
            t-=step*dt
        else:raise ArithmeticError('endpoint equations did not converge; check feasibility')
        vals=np.array([divergence(y,u),divergence(u,v),divergence(v,m)])
        grad=np.stack([u-y,v-u,m-v])
        loss=divergence(y,m)
        if np.min(vals)<-1e-10*total or abs(vals.sum()-loss)>5e-10*max(1.,total,loss):
            raise ArithmeticError('divergences did not add up')
        return Result(u,v,vals,grad,loss,self.rank,float(res),i)

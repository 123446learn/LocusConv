"""A four-bin check of Eqs. 5-8. Uses constructed values and no study data."""
import torch
from types import SimpleNamespace
from poisson_fit import decompose,kl
from nested_fit import components
def check():
    torch.set_num_threads(1)
    edges=torch.combinations(torch.arange(4))
    A=torch.zeros((6,4),dtype=torch.float64)
    A[torch.arange(len(edges))[:,None],edges]=1.
    y=torch.tensor([1.5,4,1,5,0,2.5],dtype=torch.float64)
    state=SimpleNamespace(A=A,r=y,totals=A.T@y)
    logm=torch.tensor([2.5,1.6,1,3,5,4.5],dtype=y.dtype).log().requires_grad_()
    m=logm.exp()
    pair,margin,u,checks=decompose(m,state)
    def grad(val):return torch.autograd.grad(val,logm,retain_graph=True)[0]
    gPair=grad(pair);gMargin=grad(margin)
    assert torch.allclose(pair+margin,kl(y,m),atol=1.e-10,rtol=0.)
    assert torch.allclose(margin,kl(u,m),atol=1.e-10,rtol=0.)
    assert torch.allclose(gPair,u-y,atol=1.e-10,rtol=0.)
    assert torch.allclose(gMargin,m-u,atol=1.e-10,rtol=0.)
    assert torch.allclose(gPair+gMargin,m-y,atol=1.e-10,rtol=0.)
    assert (A.T@gPair).abs().max()<1.e-10
    # Holding just the offsets fixed in both arguments would add an unwanted term.
    direct=grad(kl(u,m))
    assert torch.allclose(direct-gMargin,u*(u/m).log(),atol=1.e-10,rtol=0.)
    assert (direct-gMargin).abs().max()>1.e-2
    shift=A@torch.tensor([1.0,-.2,.6,.3],dtype=A.dtype)
    changed=decompose((logm+shift).exp(),state)
    assert abs(pair-changed[0])<1.e-10 and abs(margin-changed[1])>.01
    # Central differences resolve both switches independently.
    basis=torch.eye(6,dtype=A.dtype)
    err=[]
    for switch in range(2):
        def evaluate(t):return decompose(t.exp(),state)[switch]
        for i,b in enumerate(basis):
            eps=1.e-5
            finite=(evaluate(logm+eps*b)-evaluate(logm-eps*b))/(2*eps)
            err.append(float(abs(finite-(gPair,gMargin)[switch][i]).detach()))
    p,b,t,h,joint,uu,v,identity=components(m,state)
    assert identity<1.e-9
    for left,right in [(p,pair),(b+t,margin),(uu,u),(b,kl(u,v)),(t,kl(v,m)),(t,kl(y.sum(),m.sum())),
                       (h,p+b),(joint,p+b+t),(grad(b),v-u),(grad(t),m-v)]:
        torch.testing.assert_close(left,right,atol=1.e-10,rtol=0.)
    for bitmask in range(1,8):
        indices=[k for k,val in enumerate((4,2,1)) if bitmask&val]
        def evaluate(z):
            vec=components(z.exp(),state)
            return sum(vec[k] for k in indices)
        direct=grad(evaluate(logm))
        analytic=sum((u-y,v-u,m-v)[k] for k in indices)
        torch.testing.assert_close(direct,analytic,atol=1.e-10,rtol=0.)
        for i,axis in enumerate(basis):
            eps=1.e-5
            finite=(evaluate(logm+eps*axis)-evaluate(logm-eps*axis))/(2*eps)
            err.append(float(abs(finite-direct[i]).detach()))
    print('Pair pattern, bin shares, block total:',[round(float(x.detach()),7) for x in (p,b,t)])
    assert max(err)<1.e-8
    print('Weights, margins, gradients, recombination and shift invariance verified')
    print('Pair, margin, total:',[round(float(x.detach()),7) for x in (pair,margin,pair+margin)])
    print('Maximum absolute finite difference discrepancy:',max(err))
if __name__=='__main__':check()

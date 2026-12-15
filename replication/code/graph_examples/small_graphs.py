"""Small-graph projections, exact fibers, and paired allocation forecasts."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, lcm
from pathlib import Path
import argparse, csv, json
import numpy as np

N, REPS, SEED = 8, 2000, 20261215
SUPPORT = {
    "P4": [(1,2),(2,3),(3,4)],
    "C3": [(1,2),(2,3),(3,1)],
    "C5": [(1,2),(2,3),(3,4),(4,5),(5,1)],
    "K22": [(1,3),(1,4),(2,3),(2,4)],
    "Bridge": [(1,2),(2,3),(3,1),(1,4),(4,5),(5,6),(6,4)],
    "K4": list(combinations(range(1,5),2)),
    "K23": list(product((1,2),(3,4,5))),
    "C4+C3": [(1,3),(1,4),(2,3),(2,4),(5,6),(6,7),(7,5)],
}
# Each innermost list indexes edges (one-based) summed into one readout.
# Groups of readouts are centered separately. Last value = expected nullity.
CASES = [
    ("P4", "two edges", [[[1],[2]]], 0),
    ("C3", "two edges", [[[1],[2]]], 0),
    ("C5", "two edges", [[[1],[2]]], 0),
    ("K22", "diagonal", [[[1],[4]]], 1),
    ("K22", "same row", [[[1],[2]]], 0),
    ("Bridge", "flanking edges", [[[1],[3]]], 1),
    ("Bridge", "edge and bridge", [[[1],[4]]], 0),
    ("K4", "opposite edges", [[[1],[6]]], 2),
    ("K4", "adjacent edges", [[[1],[2]]], 1),
    ("K4", "star", [[[1],[2],[3]]], 0),
    ("K23", "one group", [[[1,2],[4,5]]], 1),
    ("K23", "two groups", [[[1,2],[4,5]],[[1,3],[4,6]]], 0),
    ("C4+C3", "square diagonal", [[[1],[4]]], 1),
]
SCENARIOS = {"stable":(.5,.5), "no_signal":(0.,0.), "reversed":(.5,-.5)}

def incidence(edges):
    n = max(max(pair) for pair in edges)
    return np.array([[int(v in e) for e in edges] for v in range(1,n+1)])

def components(edges):
    # Direct two-color check counts bipartite connected components.
    nodes = set(sum((list(e) for e in edges), []))
    nc = b = 0
    while nodes:
        first = min(nodes)
        color, queue, ok = {first:0}, [first], True
        while queue:
            v = queue.pop()
            for e in edges:
                if v not in e:
                    continue
                u = sum(e)-v
                if u not in color:
                    queue.append(u)
                    color[u] = 1-color[v]
                elif color[u] == color[v]:
                    ok = False
        nodes.difference_update(color)
        nc += 1
        b += int(ok)
    return nc,b

def reduce_rows(M):
    m = [[F(v) for v in row] for row in M]
    pivots = []
    for j in range(len(m[0])):
        r = len(pivots)
        i = next((i for i in range(r,len(m)) if m[i][j]),None)
        if i is None:
            continue
        pivots.append(j)
        m[i],m[r] = m[r],m[i]
        m[r] = [a/m[r][j] for a in m[r]]
        for k in range(len(m)):
            if k != r and m[k][j]:
                m[k] = [a-m[k][j]*b for a,b in zip(m[k],m[r])]
    return m,pivots

def kernel(M):
    rows,piv = reduce_rows(M)
    p = len(rows[0])
    ans = []
    for j in range(p):
        if j in piv:
            continue
        q = [F(0)]*p
        q[j] = F(1)
        for i,c in enumerate(piv):
            q[c] = -rows[i][j]
        scale = lcm(*(v.denominator for v in q))
        h = [int(scale*v) for v in q]
        if next(x for x in h if x) < 0:
            h = [-x for x in h]
        ans.append(h)
    return np.array(ans,dtype=int).reshape((-1,p))

def feasibility(At,m):
    # Maximize t over At @ z = m, z_e >= t. Enumerate vertices exactly.
    p = At.shape[1]
    base = [r+[0,v] for r,v in zip(At.tolist(),m)]
    r = p-len(kernel(At.tolist()))
    candidates = []
    for eq in combinations(range(p),p+1-r):
        active = [[int(k==j) for k in range(p)]+[-1,0] for j in eq]
        rows,piv = reduce_rows(base+active)
        if piv == list(range(p+1)):
            x = [row[-1] for row in rows[:p+1]]
            if min(x[:-1]) >= x[-1]:
                candidates.append(x[-1])
    t = max(candidates,default=None)
    if t is None or t < 0:
        return 'infeasible', '' if t is None else str(t)
    return ('interior' if t>0 else 'boundary'),str(t)

def readouts(p,groups):
    return [np.array([[int(j+1 in g) for j in range(p)] for g in group]) for group in groups]

def fiber(At,reads,z):
    # Dividing by Rz and subtracting the first row has the same kernel as centering.
    rows = At.tolist()
    for R in reads:
        B = [[F(int(w),1)/v for w in row] for row,v in zip(R,R@z)]
        for u in B[1:]:
            rows.append([x-y for x,y in zip(u,B[0])])
    K = kernel(rows)
    for h in K:
        assert not np.any(At@h)
        w = z + F(1,16)*h
        assert min(w)>0
        for R in reads:
            assert len(set((R@w)/(R@z)))==1
    return K

def dkl(y,mu):
    return (y*np.log(y/mu)+mu-y).sum(axis=-1)

def decompose(At):
    # Solve directly on the primal margin fiber using a null basis.
    K = kernel(At.tolist()).astype(float).T
    p = At.shape[1]
    y = np.arange(1,p+1,dtype=float)+1.
    q = .8+((np.arange(p)*7+3)%11)/4.
    w = q*(y.sum()/q.sum())
    u = y.copy()
    if K.shape[1]>0:
        for i in range(50):
            grad = K.T@np.log(u/q)
            if max(abs(grad))<1.e-13:
                break
            step = -K@np.linalg.solve(K.T@(K/u[:,None]),grad)
            while min(u+step)<=0 or dkl(u+step,q)>dkl(u,q)+1.e-13:
                step /= 2.
            u += step
    vals = list(map(float,[dkl(y,u),dkl(u,w),dkl(w,q),dkl(y,q)]))
    projection = max(abs(K.T@np.log(u/q)),default=0.)
    residual = max(abs(sum(vals[:3])-vals[-1]),max(abs(At@(u-y))),projection)
    assert residual<1.e-10 and min(vals)>-1.e-12
    return vals+[float(residual)]

def binomial(n,p):
    return np.array([comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1)])
def exact(h,s0,s1):
    # Integrate the held-out score difference. The y*log(y) terms cancel.
    n = 8*N
    cells = np.arange(n+1)
    pm = np.outer(binomial(n,(1-s0)/2),binomial(n,(1+s0)/2))
    mu = 20 + (2*cells[:,None]/N-8)*h
    common = (mu[:,None,:]+mu[None,:,:])/2
    delta = 0
    for x,split in [(-1,mu[:,None,:]),(1,mu[None,:,:])]:
        testmean = 20 + 8*s1*x*h
        delta += .5*(testmean*np.log(split/common)+common-split).sum(2)
    return (delta*pm).sum()*50/len(h)

def simulation(h,s0,s1,rng):
    # Independent training and testing repeats. Group labels are +/-1.
    x = np.array([-1,1])
    train = rng.binomial(8,(1+s0*x)/2,size=(REPS,N,2))
    test = rng.binomial(8,(1+s1*x)/2,size=(REPS,N,2))
    split = 20+(2*train.mean(1)[:,:,None]-8)*h
    base = split.mean(1,keepdims=True)
    y = 20+(2*test[:,:,:,None]-8)*h
    scores = []
    for model in (base,split):
        scores.append(dkl(y,model[:,None,:,:]).mean(axis=(1,2))*50/len(h))
    delta = scores[0]-scores[1]
    exact_loss = exact(h,s0,s1)
    se = delta.std(ddof=1)/np.sqrt(REPS)
    assert abs(delta.mean()-exact_loss)<6*se+1.e-10
    if np.any(h):
        assert exact_loss*(1 if s0==s1!=0 else -1)>0
    else:
        assert np.all(delta == 0)
    return [exact_loss, scores[0].mean(),scores[1].mean(),delta.mean(),se]

def write_csv(path,ids,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(ids.split())
        for row in rows:
            writer.writerow([format(x,'.12g') if isinstance(x,(float,np.floating)) else x for x in row])

def compute(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    geometries,projections,margins,fibers,forecast = [],[],[],[],[]
    for graph,edges in SUPPORT.items():
        At = incidence(edges)
        n,p = At.shape
        c,b = components(edges)
        k = len(kernel(At.tolist()))
        assert k == p-n+b
        geometries.append([graph,n,p,c,b,n-b,k,n-b-1,1,json.dumps(edges)])
        projections.append([graph]+decompose(At))
        for label,m in [('degree',At.sum(1).tolist()),('unit',[1]*n)]:
            margins.append([graph,label,json.dumps(m),*feasibility(At,m)])
    for g,label,y,expected in [('C3','positive margins with zero edge',[2,0,3],'boundary'),
                                ('K22','diagonal counts only',[1,0,0,1],'interior'),
                                ('P4','zero interior edge',[1,0,2],'boundary')]:
        At = incidence(SUPPORT[g])
        m = (At@y).tolist()
        verdict,t = feasibility(At,m)
        assert verdict==expected and min(m)>0
        margins.append([g,label,json.dumps(m),verdict,t])
    for g,label,groups,count in CASES:
        At = incidence(SUPPORT[g])
        p = At.shape[1]
        R = readouts(p,groups)
        z = np.array([F(1,2)]*p,dtype=object)
        B = fiber(At,R,z)
        assert len(B)==count
        h = B[0] if count else np.zeros(p,dtype=int)
        assert np.array_equal(B,fiber(At,R,np.array([F(20)]*p,dtype=object)))
        if g=='K22' and count:
            assert h.tolist()==[1,-1,-1,1]
        if g=='Bridge' and count:
            assert h.tolist()==[1,-1,1,-2,1,-1,1]
        # Verify the complete finite support of the training and test generator.
        draws = 20 + ((2*np.arange(9)-8)[:,None]*h)
        assert min(draws.ravel())>0 and np.all(draws.sum(1)==20*p)
        assert np.all(At@draws.T == (At@draws[0])[:,None])
        for r in R:
            Y = r@draws.T
            assert np.all(Y*Y[0,0] == Y[0:1,:]*Y[:,0:1])
        fibers.append([g,label,json.dumps(groups),len(kernel(At.tolist())),count,
                       json.dumps(B.tolist()),json.dumps(h.tolist()),draws.min(),draws.max()])
        for scenario,(s0,s1) in SCENARIOS.items():
            forecast.append([g,label,scenario,s0,s1,count]+simulation(h,s0,s1,rng))
    assert (len(fibers),sum(bool(row[4]) for row in fibers))==(13,6)
    write_csv(dest/'supports.csv','graph vertices edges components bipartite_components rank pairs shares total edge_order',geometries)
    write_csv(dest/'poisson.csv','graph pairs shares total full max_residual',projections)
    write_csv(dest/'feasibility.csv','graph margins values status maxmin',margins)
    write_csv(dest/'fibers.csv','graph readout groups endpoint_nullity fiber_nullity basis h y_min y_max',fibers)
    write_csv(dest/'forecasts.csv','graph readout scenario train_slope test_slope fiber_nullity expected_gain pooled_loss split_loss gain mc_se',forecast)
    print('Verified',len(geometries),'supports,',len(margins),'margin specifications,',len(fibers),'fiber designs and',len(forecast),'score contrasts.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default=Path(__file__).resolve().parent/'recomputed',type=Path)
    compute(parser.parse_args().out)

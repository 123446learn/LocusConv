"""Positive and negative controls for the scope of Eq. (7)."""
from pathlib import Path
import argparse,csv,itertools,json
import numpy as np
from count_graph import incidence,rectangular,Design,assert_interior

def components(a):
    graph={i:[] for i in range(a.shape[1])}
    for r in a:
        u,v=np.flatnonzero(r)
        graph[u].append(v);graph[v].append(u)
    color={};nb=nc=0
    for s in graph:
        if s in color:continue
        nc+=1
        color[s]=0;todo=[s];bip=True
        while todo:
            i=todo.pop()
            for j in graph[i]:
                if j not in color:
                    color[j]=1-color[i];todo.append(j)
                if color[j]==color[i]:bip=False
        nb+=int(bip)
    return nc,nb

def tests():
    r=[('Path',incidence([(0,1),(1,2),(2,3)]),[2,5,4]),
       ('Triangle',incidence([(0,1),(1,2),(2,0)]),[7,2,3]),
       ('Square',incidence([(0,1),(1,2),(2,3),(3,0)]),[2,6,3,9]),
       ('Odd cycles sharing a vertex',incidence([(0,1),(1,2),(2,0),(2,3),(3,4),(4,2)]),[1,3,7,2,4,11]),
       ('Disconnected',incidence([(0,1),(1,2),(2,0),(3,4),(4,5),(5,6),(6,3),(7,8)]),[2,4,6,1,7,6,3,4]),
       ('Masked rectangle',incidence([(0,3),(0,4),(0,5),(1,4),(1,5),(2,3),(2,5)]),[1,4,5,8,1,2,3]),
       ('Complete rectangle',rectangular(3,4),np.arange(12)+1),
       ('Zero cells',rectangular(2,3),[0,5,2,2,0,1])]
    return r
def check(out):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for k,(name,a,y) in enumerate(tests()):
        rng=np.random.default_rng(171215+k)
        p,n=a.shape;nc,b=components(a)
        design=Design(a)
        assert design.rank==n-b
        y=np.asarray(y,float)
        m=np.exp(rng.normal(size=p)*.45+.3)
        c=assert_interior(y,a)
        res=design.split(y,m,check=True)
        shifted=design.split(y,m*np.exp(a@rng.normal(size=n)*.6))
        inv=max(abs(res.terms[0]-shifted.terms[0]),np.max(abs(res.fitted-shifted.fitted)))
        h=design.hessian(res.fitted)
        eigen=np.linalg.eigvalsh(h)
        assert np.max(abs(h@a))<1e-10 and np.min(eigen)>-1e-10 and (eigen>1e-8).sum()==p-n+b
        eps=1e-5;graderr=herr=0.
        for j,e in enumerate(np.eye(p)):
            plus=design.split(y,m*np.exp(eps*e));minus=design.split(y,m*np.exp(-eps*e))
            graderr=max(graderr,np.max(abs((plus.terms-minus.terms)/(2*eps)-res.derivatives[:,j])))
            herr=max(herr,np.max(abs((plus.fitted-minus.fitted)/(2*eps)-h[:,j])))
        per=abs(res.loss-res.terms.sum())/y.sum()
        if p==n-b:assert abs(res.terms[0])<1e-10
        else:assert res.terms[0]>1e-6
        assert graderr<1e-6 and herr<1e-6 and inv<1e-9 and per<1e-11
        records.append(dict(case=name,edges=p,vertices=n,components=nc,bipartite_components=b,rank=design.rank,pattern=p-n+b,
          shares=n-b-1,volume=1,hessian_rank=int((eigen>1e-8).sum()),minimum_mass_feasible=c,pair=res.terms[0],share=res.terms[1],
          total=res.terms[2],full=res.loss,endpoint_invariance=inv,grad_error=graderr,hessian_error=herr,add_error_per_count=per,relative_residual=res.residual))
    with (out/'checks.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n');w.writeheader();w.writerows(records)
    rejected=[]
    for name,a,y in [('empty',rectangular(2,2),[0,0,0,0]),('empty row',rectangular(2,2),[0,0,2,3]),
                     ('positive margins, forced zero',incidence([(0,1),(1,2),(2,0)]),[2,0,3])]:
        try:Design(a).split(y,np.ones(len(y)),check=True)
        except ValueError as e:rejected.append(dict(case=name,margins=(a.T@y).tolist(),reason=str(e)))
        else:raise AssertionError(name)
    # Directly enumerate all labelled simple graphs at two through six vertices.
    # Retain isolates as bipartite components in this independent rank check.
    exhaustive=[]
    for nv in range(2,7):
        edges=list(itertools.combinations(range(nv),2))
        full=np.zeros((len(edges),nv))
        full[np.arange(len(edges))[:,None],edges]=1
        passed=constant=0
        for mask in range(1,1<<len(edges)):
            take=np.array([bool((mask>>j)&1) for j in range(len(edges))])
            a=full[take];rank=int(np.linalg.matrix_rank(a))
            _,b=components(a)
            assert rank==nv-b
            passed+=1;constant+=int(len(a)==rank)
        exhaustive.append(dict(vertices=nv,nonempty_graphs=passed,constant_pair=constant))
    s={'rejected':rejected,'rank_enumeration':exhaustive,'graphs':sum(t['nonempty_graphs'] for t in exhaustive),
       'maxima':{k:float(max(a[k] for a in records)) for k in ['endpoint_invariance','grad_error','hessian_error','add_error_per_count','relative_residual']}}
    (out/'controls.json').write_text(json.dumps(s,indent=2)+'\n',encoding='ascii')
    print('Positive examples',len(records),'rejections',len(rejected),'rank checks',s['graphs'],s['maxima'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('graph'))
    check(p.parse_args().out)

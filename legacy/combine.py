"""Join the locked core and profile comparisons, checking overlap and grid equality."""
from pathlib import Path
import argparse,hashlib,json,os
import numpy as np,pandas as pd
ROOT=Path(os.environ.get('CONTACT_STUDY',Path(__file__).resolve().parents[1]))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for z in iter(lambda:f.read(1048576),b''):h.update(z)
    return h.hexdigest()
def J(p):return json.loads(p.read_text(encoding='utf8'))
def run(a,b,out):
    out.mkdir(parents=True,exist_ok=True)
    info={}
    for p in [a,b]:
        obj=J(p/'RESULTS.json')
        for k,d in obj['tables'].items():assert sha(p/k)==d['sha256']
    for name in ['metrics.csv','blocks.csv','distances.csv','errors.csv','events.csv.gz']:
        x,y=[pd.read_csv(f/name,float_precision='round_trip') for f in [a,b]]
        assert set(x.model).isdisjoint(set(y.model)) and set(x.columns)==set(y.columns)
        z=pd.concat([x,y],ignore_index=True)
        if name=='metrics.csv':
            assert (z.groupby(['study','chrom','kb'])[['truth','budget','n_pairs','blocks','n_shape','n_response']].nunique()==1).all().all()
        z.to_csv(out/name,index=False,compression={'method':'gzip','compresslevel':3,'mtime':0} if name.endswith('gz') else None)
        info[name]=dict(rows=len(z),sha256=sha(out/name))
    for fp in a.glob('*/average_maps.npz'):
        other=b/fp.parent.name/fp.name
        target=out/fp.parent.name/fp.name
        target.parent.mkdir(exist_ok=True,parents=True)
        with np.load(fp) as X,np.load(other) as Y:
            shared=set(X)&set(Y)
            assert shared=={'pp','Y','N','Y_10','N_10','valid_10','Y_20','N_20','valid_20'}
            for k in shared:assert np.array_equal(X[k],Y[k],equal_nan=True)
            np.savez(target,**{**dict(X),**dict(Y)})
    evidence=dict(sources=[sha(p/'RESULTS.json') for p in [a,b]],tables=info)
    (out/'RESULTS.json').write_text(json.dumps(evidence,indent=2))
    print({k:v['rows'] for k,v in info.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--core',type=Path,default=ROOT/'results')
    p.add_argument('--extra',type=Path,default=ROOT/'profile_results')
    p.add_argument('--out',type=Path,default=ROOT/'combined')
    a=p.parse_args();run(a.core,a.extra,a.out)

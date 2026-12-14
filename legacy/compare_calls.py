"""Compare every metric column and all individual call records, including fixed quotas."""
from pathlib import Path
import pandas as pd,numpy as np,json,argparse
ROOT=Path(__file__).resolve().parents[1]
def check(where,out):
    out.mkdir(parents=True,exist_ok=True)
    info={}
    for name in ['all_results','pool_results','objective_results']:
        old=pd.read_csv(ROOT/name/'events.csv.gz');new=pd.read_csv(where/name/'events.csv.gz')
        keys=['study','chrom','model','seed','kb','bin25']
        same=old.equals(new)
        if not same:
            diff=old.merge(new,how='outer',indicator=True).query("_merge!='both'")
            diff.to_csv(out/(name+'_call_changes.csv'),index=False)
        assert not old.duplicated(keys).any() and not new.duplicated(keys).any()
        a=pd.read_csv(ROOT/name/'metrics.csv').set_index(keys[:-1])
        b=pd.read_csv(where/name/'metrics.csv').set_index(keys[:-1])
        assert set(a)==set(b) and a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
        b=b.loc[a.index,a.columns]
        delta=(a-b).abs()
        delta.to_csv(out/('expanded_'+name+'_diff.csv'))
        info[name]=dict(exact_event_match=same,n_events=len(new),n_scores=len(a),n_fields=len(a.columns),
            missing_mismatch=int((a.isna()!=b.isna()).sum().sum()),
            full_differences={k:float(v) if np.isfinite(v) else None for k,v in delta.max().items()},
            fields_above_1e_6={k:int(v) for k,v in (delta>1.e-6).sum().items() if v>0})
        print(name,len(new),'call records, identical:',same,'changes above tolerance:',info[name]['fields_above_1e_6'])
    (out/'metric_comparison.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'computed/complete_cpu')
    p.add_argument('--out',type=Path,default=ROOT/'computed/metric_comparison')
    a=p.parse_args();check(a.input,a.out)

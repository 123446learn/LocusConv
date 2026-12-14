"""Check matched screen results against earlier methods and independently recovered tables."""
from pathlib import Path
import pandas as pd,numpy as np
import argparse
from study import ROOT,write
def compare_reference(current,previous):
    record={}
    for stem in ['coverage','replicates','effects','matched','observed','positions','proposals','proximity','support_by_chr','support_by_draw','support_by_site']:
        def read(d):return pd.read_csv(d/(stem+'.csv'),float_precision='round_trip')
        a=read(current);b=read(previous)
        assert list(a)==list(b)
        if 'model' in a:
            if 'seed' in b:b=b[b.seed=='mean3']
            common=set(a.model)&set(b.model)
            assert len(common)==8,common
            a=a[a.model.isin(common)];b=b[b.model.isin(common)]
        if stem=='effects':
            k=['kb','Mb','first','second','metric']
            mapped=a.set_index(k)
            rec=[]
            for row in b.itertuples():
                key=(row.kb,row.Mb,row.first,row.second,row.metric)
                if key in mapped.index:
                    r=mapped.loc[key]
                    delta=[r.estimate,r.lo,r.hi]
                else:
                    r=mapped.loc[(row.kb,row.Mb,row.second,row.first,row.metric)]
                    delta=[-r.estimate,-r.hi,-r.lo]
                rec.append(delta)
            np.testing.assert_allclose(rec,b[['estimate','lo','hi']].values,rtol=1.e-9,atol=1.e-12)
        else:
            def sort(x):return x.sort_values(list(x.columns)).reset_index(drop=True)
            pd.testing.assert_frame_equal(sort(a),sort(b),check_exact=False,rtol=1.e-9,atol=1.e-12)
        record[stem]=len(b)
    return record
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--current',type=Path,default=ROOT/'computed')
    p.add_argument('--reference',type=Path,default=ROOT/'summaries')
    p.add_argument('--out',type=Path,default=ROOT/'computed/extension_report.json')
    opt=p.parse_args()
    counts={'shared_screen':compare_reference(opt.current/'screen',opt.reference/'term_support')}
    for folder in ['screen','intensity','nested']:
        checks={}
        for f in sorted((opt.reference/folder).glob('*.csv')):
            t=pd.read_csv(opt.current/folder/f.name)
            a=pd.read_csv(f)
            tol=1.e-6 if f.stem in {'mean_errors','by_map','by_distance','total_changes'} else 1.e-11
            pd.testing.assert_frame_equal(t,a,rtol=1.e-8,atol=tol,check_exact=False)
            checks[f.stem]=len(t)
        counts[folder]=checks
    assert [len(counts[key]) for key in ['shared_screen','screen','intensity','nested']]==[11,15,6,11]
    print('Compared',sum(len(v) for v in counts.values()),'tables or earlier subgroups.')
    write(opt.out,counts)

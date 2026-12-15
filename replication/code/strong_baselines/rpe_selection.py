"""Reconstruct the training IDs in Table S11 from the normal-input panel."""
from pathlib import Path
import csv

# Ordered 2.5 Mb block identifiers, zero-based. The starting panel is fixed.
PANEL={
 4:[0,2,4,10,11,14,16,27,32,34,35,38,40,46,52,55,58,63,65,68,69,73,75],
 11:[2,3,4,5,10,11,14,16,22,24,26,30,31,33,35,38,39,41,43,44,48,49,51]}
GROUPS={4:[[0,2,4,16,27],[34,35,40,52,55],[58,68,69,73,75]],
        11:[[2,3,14,16],[24,26,35],[38,39,48,49,51]]}

def roster():
    out=[]
    for chrom,blocks in PANEL.items():
        reason={}
        use=sorted(blocks)
        for run,pos in enumerate(((4,9,14,19),(4,9,14)),1):
            excluded={use[j-1] for j in pos}
            for j in use:
                if j in excluded:
                    reason[j]=f'reserved_{run}'
                elif any(abs(j-k)==1 for k in excluded):
                    reason[j]=f'neighbor_{run}'
            use=[j for j in use if j not in reason]
        assert use==sum(GROUPS[chrom],[])
        assert all(v[0]-u[-1]>=3 for u,v in zip(GROUPS[chrom],GROUPS[chrom][1:]))
        for j in blocks:
            withheld=next((i+1 for i,g in enumerate(GROUPS[chrom]) if j in g),'')
            out.append((chrom,j,reason.get(j,'training'),withheld))
    assert len(out)==46
    assert sum(not r[2].endswith('_1')for r in out)==35
    assert sum(r[2]=='training'for r in out)==27
    assert [sum(bool(r[3]) and r[3]!=j for r in out) for j in [1,2,3]]==[18,19,17]
    return out

if __name__=='__main__':
    import sys
    f=csv.writer(sys.stdout,lineterminator='\n')
    f.writerow(['chromosome','block','status','withheld_group'])
    f.writerows(roster())

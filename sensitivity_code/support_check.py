"""Compare the sparse profile support rule with the original normal-input mask."""
from rebuild import *
def fullcheck(c):
 (i,j,count,v),h=read(c);n=len(v);nn=(n+3)//4*4
 good=np.pad(v,(0,nn-n)).reshape(-1,4).all(1);a=np.zeros((nn//4,nn//4),bool)
 keep=(count>0)&(j//4-i//4>=2)&v[i]&v[j];a[i[keep]//4,j[keep]//4]=True
 a=a|a.T;deg=(a & good[None,:]).sum(1)[good]
 return dict(chrom=c,minimum=int(min(deg[deg>0])),n_low=int(((deg>0)&(deg<3)).sum()),zero=int((deg==0).sum()))
if __name__=='__main__':
 r=[fullcheck(c)for c in COHORTS['RPE']]
 write(O/'support.json',r);print(r)

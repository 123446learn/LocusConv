"""Export the fixed normal-input feature illustration. Uses one model and no evaluation labels."""
from pathlib import Path
import argparse
import torch,numpy as np
from study import ROOT,configure,normal,J,sha,read_arrays
from model import model
def export(out):
    configure()
    z=normal('RPE','chr1');node=z['node']
    p=ROOT/'weights/fold1/Full_s7.pt'
    assert sha(p)==J(ROOT/'weights/WEIGHTS.json')['fold1/Full_s7.pt']
    m=model(7)
    m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));m.eval()
    i,j=132,143
    regions=np.flatnonzero((z['pp'][:,0]>=110)&(z['pp'][:,1]<190))
    ex=np.argwhere((z['pp']==[i,j]).all(axis=1))[0,0]
    with torch.no_grad():
        h=m.encoder(torch.tensor(node)).numpy()
    order=np.arange(110,190)
    ctx=np.arange(130,146)
    raw=node[order,:30].reshape(80,6,5).transpose(1,0,2).reshape(6,-1)
    valid=node[order,30:60].reshape(80,6,5).transpose(1,0,2).reshape(6,-1)
    x=h[i];y=h[j]
    train=read_arrays(ROOT/'data/fold1/chr4_fit.npz')
    block=train['blocks'][0];sel=train['pairs'][:,0]//100==block
    data=dict(pairs=z['pp'][regions]-110,normal=z['N'][regions],node_enc=h[ctx],pair=np.stack([x+y,abs(x-y),x*y]),tracks=raw,masks=valid,
        base_features=z['x'][ex],profile_ok=z['av'][ex],training_block=block,training_edges=train['pairs'][sel]-100*block,
        training_counts=train['counts'][sel])
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**data)
    print('Normal example',i,j,'side features',z['av'][ex],'training block',block,'exposure',train['exposure'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'summaries/encoder_example.npz')
    export(p.parse_args().out)

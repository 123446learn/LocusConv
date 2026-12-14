"""Rerun numerical checks on the authorized fitting slices without optimization."""
from pathlib import Path
import os,sys,subprocess,json
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CONTACT_STUDY']=str(BASE)
dest=BASE/'computed/gradient_checks'
def launch(module,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/(module+'.py')),*map(str,args)],check=True)
if __name__=='__main__':
    dest.mkdir(parents=True,exist_ok=True)
    launch('switch_demo')
    total={}
    for fold in [1,2,3]:
        for name in ['fit','profile_fit','poisson_fit','objective_fit']:
            launch(name,'--fold',fold,'--out',dest/name,'--device','cpu','--check')
            f=dest/name/f'fold{fold}'/'preflight.json'
            assert f.is_file() and not list(f.parent.glob('*.pt'))
            total[name+'_'+str(fold)]=True
        launch('readout','--fold',fold,'--out',dest)
        file='readout_'+str(fold)+'.csv'
        new=pd.read_csv(dest/file);old=pd.read_csv(BASE/'summaries/tables'/file)
        pd.testing.assert_frame_equal(new,old,atol=1.e-9,rtol=1.e-9,check_exact=False)
        total[file]=len(new)
    print(total)
    (dest/'checked.json').write_text(json.dumps(total,indent=2)+'\n')

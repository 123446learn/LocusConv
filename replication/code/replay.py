from pathlib import Path
import os,sys,subprocess,hashlib,json
root=Path(__file__).resolve().parent
for f,h in json.loads((root/'SHA256.json').read_bytes()).items():
 assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
for d,prog in [(root,'effects.py'),(root/'matched','effects.py'),(root,'compare.py')]:
 env=dict(os.environ,TRANSFER_DIR=str(d),LOCUS_LEGACY=str(root),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
 subprocess.run([sys.executable,'-B',str(root/prog)],env=env,cwd=root,check=True)
print('Verified fixed-list scores, spatial contrasts and rank certificate.')

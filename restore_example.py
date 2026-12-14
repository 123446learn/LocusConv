"""Restore the separately distributed six example arrays into a source checkout."""
import argparse,hashlib,zipfile,sys
from pathlib import Path
from check import ROOT,readj,sha,verify

def restore(zfile):
    index=readj(ROOT/'SHA256.json')
    keys={'demo/'+p+'.npz' for p in ('H9_chr21','RPE_chr22','H9_chr21_expected','RPE_chr22_expected','normalization','parameters')}
    if keys!={n for n in index if n.startswith('demo/') and n.endswith('.npz')}:
        raise ValueError('Unexpected example inventory.')
    # Validate every source and every incoming byte before creating any file.
    for name,digest in index.items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT):raise ValueError('Out-of-tree path')
        if name in keys and not p.exists():continue
        if not p.is_file() or sha(p)!=digest:raise ValueError('Modified or missing file: '+name)
    with zipfile.ZipFile(zfile) as z:
        if len(z.infolist())!=6 or set(z.namelist())!=keys or sum(i.file_size for i in z.infolist())>12000000:
            raise ValueError('Expected the matching KBS_demo_arrays.zip file.')
        files={name:z.read(name) for name in keys}
        for name,data in files.items():
            if hashlib.sha256(data).hexdigest()!=index[name]:
                raise ValueError('Example array checksum mismatch: '+name)
    count=0
    for name,data in files.items():
        p=ROOT/name
        if p.exists():continue
        with p.open('xb') as fp:fp.write(data)
        count+=1
    result=verify(require_demo=True)
    print('Restored',count,'arrays. Verified',result['verified_files'],'indexed files.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    restore(p.parse_args().archive)

"""Verify the separately supplied private archive and extract a fresh offline working copy."""
import argparse,hashlib,json,os,shutil,zipfile,stat
from pathlib import Path,PurePosixPath
from check import ROOT,readj,sha,verify
def prepare(archive,dest):
    verify(require_demo=False)
    expected=readj(ROOT/'companions.json')
    if not archive.is_file() or sha(archive)!=expected['archive_sha256']:raise ValueError('Expected the original offline archive.')
    if dest.exists() or dest.is_relative_to(ROOT):raise ValueError('Use a new folder outside the source tree.')
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('SHA256.json'))
        if hashlib.sha256(z.read('SHA256.json')).hexdigest()!=expected['archive_manifest']:raise ValueError('Wrong manifest.')
        if len(manifest)!=737 or len(z.namelist())!=738 or set(z.namelist())!=set(manifest)|{'SHA256.json'}:
            raise ValueError('Archive inventory differs.')
        if len({n.casefold() for n in z.namelist()})!=738:raise ValueError('Case collision')
        for f in z.infolist():
            key=f.filename
            if any(c in key for c in (':','\\','\0')) or '..' in PurePosixPath(key).parts or PurePosixPath(key).is_absolute() or stat.S_ISLNK(f.external_attr>>16):
                raise ValueError('Unsafe member')
            if not (dest/key).resolve().is_relative_to(dest):raise ValueError('Unsafe destination')
        for src,folder in (('legacy','code'),('adapt_cpu','adapt_cpu')):
            for file in (ROOT/src).glob('*.py'):
                if file.name=='__init__.py':continue
                if manifest.get(folder+'/'+file.name)!=sha(file):raise ValueError(file.name+' is different from the offline source')
        dest.mkdir(parents=True,exist_ok=False)
        for f in z.infolist():
            p=dest/f.filename
            p.parent.mkdir(exist_ok=True,parents=True)
            with z.open(f) as inp,p.open('xb') as out:shutil.copyfileobj(inp,out,1<<20)
            if f.filename in manifest and sha(p)!=manifest[f.filename]:raise ValueError('Hash mismatch: '+f.filename)
    print('Independent copy ready. All',len(manifest),'indexed files verified. No training has been run.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    prepare(a.archive.resolve(),a.destination.resolve())

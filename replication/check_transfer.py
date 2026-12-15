"""Replay aggregate comparisons in a clean local directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    src = work / 'tables'
    for archive in [root / 'Transfer_checks.zip', root.parent / 'Electronic_tables.zip']:
        shutil.copyfile(archive, work / archive.name)
    with zipfile.ZipFile(work / 'Transfer_checks.zip') as archive:
        manifest = json.loads(archive.read('SHA256.json'))
        assert set(manifest) | {'SHA256.json'} == set(archive.namelist())
        for path, expected in manifest.items():
            if not (src / path).resolve().is_relative_to(src):
                raise ValueError(path)
            assert hashlib.sha256(archive.read(path)).hexdigest() == expected
        archive.extractall(src)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for key in ('TRANSFER_DIR','CONTACT_STUDY','LOCUS_LEGACY','HISTORICAL','DATA_HOME'):
        env.pop(key, None)

    def run(folder, program, *arguments):
        print('Checking', folder, program, flush=True)
        subprocess.run([sys.executable,'-B',program,*map(str,arguments)], cwd=src / folder, env=env, check=True)

    for folder, prog in [('graph_examples','small_graphs.py'),('route_supports','routes.py'),
                         ('strong_baselines','recompute.py'),('conditional','recompute.py')]:
        outputs = work / folder
        extra = [] if folder=='graph_examples' else ['--submission', work]
        run(folder,prog,'--out',outputs,*extra)
        base = src / folder
        if folder in ('conditional','strong_baselines'):
            base = base / 'results'
        expected = sorted(f.name for f in base.glob('*.csv'))
        assert expected and expected==sorted(f.name for f in outputs.glob('*.csv'))
        for filename in expected:
            pd.testing.assert_frame_equal(pd.read_csv(base / filename),pd.read_csv(outputs / filename),atol=1e-8,rtol=1e-8)
    run('figure10','figure10.py','--submission',work,'--out',work / 'figures')
    run('.','figure8.py')
    run('.','replay.py')
    run('LocusConv_tuning','adapt_stats.py')
    run('H9_coverage','infer_stats.py')
    run('equal_budget','equal_budget.py','--out',work / 'equal_budget')
    pd.testing.assert_frame_equal(pd.read_csv(src/'equal_budget/matched_means.csv'),pd.read_csv(work/'equal_budget/matched_means.csv'),rtol=1.e-8,atol=1.e-8)
    run('equal_budget','figure11.py','--out',work / 'figures')
    print('PASS   Replayed the transfer and graph checks.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Python assertions must be enabled.')
    main()

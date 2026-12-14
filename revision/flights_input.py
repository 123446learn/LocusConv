"""Create a small monthly origin-by-destination table from a local data archive.
Only the verified CSV member is parsed as data. Nothing is installed or executed.
Usage: python flights_input.py nycflights13-0.0.3.tar.gz --out inputs
"""
import argparse, csv, hashlib, io, json, tarfile, zipfile
from collections import Counter
from pathlib import Path
URL="https://files.pythonhosted.org/packages/a1/6a/ce6fe2de399a54e1fc4c4b60c61987854974b936bab6d0f6444bc76939db/nycflights13-0.0.3.tar.gz"
SHA="d9ef2f5cf1bebca7e30b4daf69dcd7a8fd71f25b7196f5dc489879ad7e3e8a37"
MEMBER="nycflights13-0.0.3/nycflights13/data/flights.csv.zip"
ORIGINS=('EWR','JFK','LGA')
def digest(b):return hashlib.sha256(b).hexdigest()
def process(package,out):
    out.mkdir(exist_ok=True,parents=True)
    if digest(package.read_bytes())!=SHA:raise ValueError('Archive checksum mismatch')
    with tarfile.open(package,'r:gz') as t:
        b=t.extractfile(MEMBER).read()
    with zipfile.ZipFile(io.BytesIO(b)) as archive:
        assert archive.namelist()==['flights.csv']
        raw=archive.read('flights.csv')
    reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    jan=Counter();counts=Counter();missing=Counter()
    for row in reader:
        mo=int(row['month']);o,d=row['origin'],row['dest']
        assert int(row['year'])==2013 and 1<=mo<=12 and o in ORIGINS and len(d)==3
        counts[mo,o,d]+=1
        if row['dep_time'] in ('','NA','NaN'):missing[mo]+=1
        if mo==1:jan[d]+=1
    assert sum(counts.values())==336776
    busy=sorted(jan,key=lambda d:(-jan[d],d))[:20]
    assert len(busy)==20
    dest=busy+['Other']
    files={}
    monthly=[]
    for mo in range(1,13):
        total=sum(v for (m,o,d),v in counts.items() if m==mo)
        grouped=Counter()
        for (m,o,d),v in counts.items():
            if mo==m:grouped[o,d if d in busy else 'Other']+=v
        matrix=[[grouped[o,d] for d in dest] for o in ORIGINS]
        assert sum(map(sum,matrix))==total
        present=all(sum(v)>0 for v in list(matrix)+list(zip(*matrix)))
        if not present:raise ValueError('Report empty margins and restrict support before proceeding')
        name='month_%02d.csv'%mo
        buf=io.StringIO()
        writer=csv.writer(buf,lineterminator='\n')
        writer.writerow(['origin']+dest)
        for o,row in zip(ORIGINS,matrix):writer.writerow([o]+row)
        data=buf.getvalue().encode('ascii')
        (out/name).write_bytes(data)
        files[name]=digest(data)
        monthly.append(dict(month=mo,n=total,missing_departure_time=missing[mo],zero_cells=sum(int(v==0) for r in matrix for v in r)))
    info=dict(url=URL,sha256=SHA,internal_path=MEMBER,raw_csv_sha256=digest(raw),
              documentation='https://nycflights13.tidyverse.org/reference/flights.html',
              archive='nycflights13 0.0.3 (Python data distribution)',origin=list(ORIGINS),destination=dest,
              unit='One flight record, including those with missing departure time',
              january_rank=sorted(jan.items(),key=lambda p:(-p[1],p[0]))[:21],monthly=monthly,files=files)
    (out/'provenance.json').write_bytes((json.dumps(info,indent=2)+'\n').encode('ascii'))
    print('Total records', sum(counts.values()), 'missing departure times',sum(missing.values()),'zero cells',sum(r['zero_cells'] for r in monthly))
    print('Cutoff',info['january_rank'][-2:])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=Path);p.add_argument('--out',default=Path('inputs'),type=Path)
    a=p.parse_args();process(a.package,a.out)

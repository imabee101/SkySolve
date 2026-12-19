"""Generate the offline tables. See SOURCES.md for input provenance."""
import numpy as np, gzip, csv, math, sys, pathlib
from skyfield.api import load, load_file
from skyfield.framelib import itrs
from skyfield_data import get_skyfield_data_path
from datetime import datetime,timezone
root=pathlib.Path('data')
def stars():
    out=[]
    with gzip.open(sys.argv[1],'rt',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            mag=float(row['mag'])
            if mag>5.4 or int(row['id'])==0:continue
            v=np.array([float(row[k])+28*float(row['v'+k] or '0') for k in 'xyz'])
            out.append((mag,v/np.linalg.norm(v)))
    catalog=np.zeros((len(out),3))
    n=0
    for _,v in sorted(out,key=lambda x:x[0]):
        if n and (catalog[:n]@v).max()>math.cos(math.radians(.09)):continue
        catalog[n]=v;n+=1
    catalog[:n].astype('<f4').tofile(root/'stars.bin')
    print(n,'stars')
def moon():
    eph=load_file(str(pathlib.Path(get_skyfield_data_path())/'de421.bsp'))
    ts=load.timescale(builtin=True)
    times=np.arange(datetime(2024,1,1,tzinfo=timezone.utc).timestamp(),
                 datetime(2033,1,1,tzinfo=timezone.utc).timestamp()+1,7200)
    with (root/'lunar.bin').open('wb') as f:
        for group in np.array_split(times,40):
            t=ts.from_datetimes([datetime.fromtimestamp(x,timezone.utc) for x in group])
            xyz=eph['earth'].at(t).observe(eph['moon']).position.km
            rot=itrs.rotation_at(t)
            data=np.vstack((xyz,rot[2],rot[0])).T
            data.astype('<f4').tofile(f)
    print(len(times),'lunar positions')
if __name__=='__main__':stars();moon()

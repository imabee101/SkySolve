"""Synthetic withheld location, UTC and star IDs. The sky engine sees only centroids and calibration."""
from skyfield.api import load, load_file, wgs84
from skyfield_data import get_skyfield_data_path
import json,numpy as np,math,pathlib
from datetime import datetime,timezone,timedelta
ts=load.timescale(builtin=True)
eph=load_file(str(pathlib.Path(get_skyfield_data_path())/'de421.bsp'))
stars=np.fromfile('data/stars.bin',dtype='<f4').reshape(-1,3).astype(float)
unit=lambda x:x/np.linalg.norm(x)
rng=np.random.default_rng(491)
def trial(lat,lon,when,px,tilt):
    site=wgs84.latlon(lat,lon,elevation_m=110)
    earth=eph['earth']
    t=ts.from_datetime(when)
    local=(earth+site).at(t)
    moon=unit(local.observe(eph['moon']).position.km)
    up=site.rotation_at(t)[2]
    def ref(s):
        a=np.degrees(np.arcsin(np.clip(up@s,-1.,1.)))
        return unit(s+unit(up-s*np.dot(up,s))*np.radians(1.02/60/np.tan(np.radians(a+10.3/(a+5.11)))))
    fwd=unit(moon+0.04*up+np.cross(moon,up)*.13)
    right=unit(np.cross(fwd,up));U=unit(np.cross(right,fwd))
    R=np.array([right,U,-fwd])
    def pix(s):
        x,y,z=R@ref(s)
        return np.array([960-1500*x/z,720+1500*y/z])+rng.normal(size=2)*px
    pts=[]
    for j in np.where((stars@fwd>.72)&(stars@up>.24))[0]:
        p=pix(stars[j])
        if 10<p[0]<1910 and 10<p[1]<1430 and np.linalg.norm(p-pix(moon))>52:pts.append(p.tolist())
        if len(pts)==25:break
    pts.insert(2,[307.,843.]);pts.insert(6,[1649.,574.])
    vertical=unit(R@up+np.radians(tilt)*unit(rng.normal(size=3)))
    return dict(day=int(when.timestamp()/86400),focal=1500.,center=[960.,720.],stars=pts,up=vertical.tolist(),moon=pix(moon).tolist())
truth=[];obs=[]
places=[(-28.71,-49.3),(51.5,-.12),(35.68,139.69),(1.35,103.82),(-33.86,151.2),(40.7,-74.0)]
for i,(lat,lon) in enumerate(places):
    base=datetime(2026,1+2*i,1,0,0,tzinfo=timezone.utc)+timedelta(seconds=397)
    site=eph['earth']+wgs84.latlon(lat,lon)
    times=[base+timedelta(hours=j) for j in range(24*30)]
    local=site.at(ts.from_datetimes(times))
    sky=local.observe(eph['moon']).apparent().altaz()[0].degrees
    solar=local.observe(eph['sun']).apparent().altaz()[0].degrees
    ok=np.where((sky>30)&(sky<72)&(solar< -15))[0]
    for j in [1,len(ok)//2]:
        d=times[ok[j]]
        for px,grav in [(0.,0.),(0.7,0.15)]:
            obs.append(trial(lat,lon,d,px,grav))
            truth.append([d.timestamp(),lat,lon,px,grav])
json.dump(obs,open('tests/observations.json','w'))
json.dump(truth,open('tests/truth.json','w'))

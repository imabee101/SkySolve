"""Learn compact binary intensity tests on repeatable feature tracks.
Pass a folder of training-only RGB frames. Rebuild all atlases after training."""
from pathlib import Path
import sys,cv2,numpy as np
cv2.setNumThreads(2)
folder=Path(sys.argv[1])
names=sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg'))[:200]
if len(names)<15:raise SystemExit('Need at least 15 training frames')
rng=np.random.default_rng(1147)
def gray(i):
    img=cv2.imread(str(names[i]),0)
    return cv2.resize(img,None,fx=640/max(img.shape),fy=640/max(img.shape),interpolation=cv2.INTER_AREA)
a=[];b=[]
for i in range(0,len(names)-13,5):
    x=gray(i);y=gray(i+int(rng.integers(4,14)))
    pt=cv2.goodFeaturesToTrack(x,350,.004,8)
    if pt is None: continue
    dst,ok,_=cv2.calcOpticalFlowPyrLK(x,y,pt,None)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(y,x,dst,None)
    valid=(ok*ok2).ravel().astype(bool)&(np.linalg.norm((back-pt)[:,0],axis=1)<.6)
    x=cv2.blur(x,(5,5));y=cv2.blur(y,(5,5))
    for p,q in zip(pt[valid,0],dst[valid,0]):
        if not all(19<t[0]<x.shape[1]-19 and 19<t[1]<x.shape[0]-19 for t in (p,q)):continue
        a.append(cv2.getRectSubPix(x,(31,31),tuple(p)))
        b.append(cv2.getRectSubPix(y,(31,31),tuple(q+rng.normal(0,.7,2))))
if len(a)<400:raise SystemExit("Too few reliable tracks. Try sharper frames with more overlap.")
idx=rng.permutation(len(a))[:5000]
a=np.asarray(a)[idx];b=np.asarray(b)[idx]
tests=rng.integers(-15,16,size=(16000,4))
tests=tests[(np.linalg.norm(tests[:,:2],axis=1)<16)&(np.linalg.norm(tests[:,2:],axis=1)<16)]
tests=tests[np.linalg.norm(tests[:,:2]-tests[:,2:],axis=1)>4][:8192]
def bits(data):
    x,y,u,v=(tests+15).T
    return (data[:,y,x]>data[:,v,u]).T
A=bits(a);B=bits(b)
score=(A!=B).mean(axis=1)+.55*np.abs(A.mean(axis=1)-.5)
F=(A[:,:900].astype('f')-.5)*2
pool=np.argsort(score)[:2450]
cost=score[pool].copy()
F=F[pool]
chosen=[]
for k in range(256):
    m=np.argmin(cost);chosen.append(pool[m])
    cost+=.9*np.maximum(np.abs(F@F[m]/F.shape[1])-.22,0.)**2
    cost[m]=999.
def stats(i):return (A[i]!=B[i]).mean(),(A[i]!=np.roll(B[i],311,axis=1)).mean()
print('Tracks:',len(a),'Candidates:',len(tests),'random vs trained bit mismatch for pairs and non-pairs:',stats(slice(256)),stats(chosen))
tests[chosen].astype('i1').tofile('data/fern.bin')
tests[:256].astype('i1').tofile('data/control.bin')

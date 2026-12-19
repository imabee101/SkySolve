"""Prepare benchmark from public data. Usage: prepare.py tum|garden|sparse src_dir output_dir"""
import sys,pathlib,json,cv2,numpy as np
from scipy.spatial.transform import Rotation
dataset=sys.argv[1]
root=pathlib.Path(sys.argv[2]);dst=pathlib.Path(sys.argv[3])
dst.mkdir(parents=True,exist_ok=True)
gt=np.loadtxt(root/'groundtruth.txt')
rgb=sorted((root/'rgb').glob('*.png'));depth=sorted((root/'depth').glob('*.png'))
times=np.array([float(p.stem) for p in depth])
if dataset=='tum':
    cam=dict(w=640,h=480,f=525.,cx=319.5,cy=239.5)
    first,step,last=200,20,761
else:
    fx,fy,cx,cy=np.loadtxt(root/'calibration.txt')
    cam={'w':640,'h':401,'f':fx*640/743,'cx':(cx+.5)*640/743-.5,'cy':(cy+.5)*401/465-.5}
    first,step,last=0,8 if dataset=='garden' else 32,673
def frame(i,ref=False):
    rgbfile=rgb[i];t=float(rgbfile.stem)
    row=gt[np.argmin(abs(gt[:,0]-t))]
    rotation=Rotation.from_quat(row[4:]).as_matrix()
    img=cv2.imread(str(rgbfile),0)
    if dataset!='tum':
        img=cv2.resize(img,(640,401),interpolation=cv2.INTER_AREA)
        lo,hi=np.percentile(img,[2,98]);img=np.clip((img.astype(float)-lo)*200/max(30,hi-lo)+25,0,255).astype('u1')
    img.tofile(dst/f'{i}.gray')
    if ref:
        z=cv2.imread(str(depth[np.argmin(abs(times-t))]),-1)
        if dataset!='tum':z=cv2.resize(z,(640,401),interpolation=cv2.INTER_NEAREST_EXACT)
        np.rint(z/5).astype('<u2').tofile(dst/f'{i}.mm')
    return dict(image=f'{i}.gray',depth=f'{i}.mm',center=row[1:4].tolist(),camera_to_enu=rotation.tolist(),camera=cam)
out=dict(name=dataset+' local test',origin=None,survey_error_m=None,frames=[frame(i,True) for i in range(first,last,step)])
json.dump(out,open(dst/'survey.json','w'))
json.dump([frame(i) for i in range(first+step//2,last,step)],open(dst/'queries.json','w'))

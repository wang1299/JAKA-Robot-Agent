"""Export real Gaussian renders and a compact local WebGL preview from an InfiniSplat pose run."""
from pathlib import Path
import sys
import subprocess
import json
import numpy as np
from PIL import Image


def cameras(path):
    obj=json.loads(path.read_bytes())
    return [np.array([row['matrix'] for row in obj[k]]) for k in ('extrinsics','intrinsics')]

def unit(v):
    return np.asarray(v)/np.linalg.norm(v)

def overview(center,angle,dist):
    axis=unit([.5,.866,0])
    forward=axis*np.cos(angle)+np.array([0,0,-1])*np.sin(angle)
    r=unit(np.cross(forward,[0,0,1]))
    return np.column_stack([r,np.cross(forward,r),forward,center-forward*dist])

def run(out,source,renderer):
    pose,k=cameras(out/'cameras.json')
    prior,_=cameras(source/'prior_camera.json')
    assert pose.shape==prior.shape==(76,4,4)
    # --no_cam_align preserves rotations, only the spacing normalisation changes scale.
    a,b=pose[:,:3,3],prior[:,:3,3]
    factor=float((a*b).sum()/(b*b).sum())
    residual=np.linalg.norm(a/factor-b,axis=1).max()
    assert factor>0 and residual<.001 and np.max(abs(pose[:,:3,:3]-prior[:,:3,:3]))<.001
    print('scene scale',factor,'camera export residual (m)',residual,flush=True)
    w,h=json.loads((out/'run.json').read_bytes())['resolution']
    preview=out/'preview'
    preview.mkdir(exist_ok=True)
    from plyfile import PlyData
    raw=PlyData.read(out/'gaussians.ply')['vertex'].data
    points=np.column_stack([raw[n] for n in 'xyz'])/factor
    ok=np.isfinite(points).all(1)
    print('gaussians',len(raw), 'finite',int(ok.sum()),'metric bounds',np.percentile(points[::10],[1,50,99],axis=0),flush=True)
    # Centre the three overview cameras on the occupied extent in the desk-aligned frame.
    basis=overview(np.zeros(3),0.,1.)[:,[0,2]]
    axis_points=points[ok][::8]@basis
    center=basis@np.percentile(axis_points,[.5,99.5],axis=0).mean(axis=0)+np.array([0.,0.,1.1])
    views=[]
    def add(name,mat,lens,size,cut=100,bg=.045):
        views.append(dict(name=name,mat=mat[:3].tolist(),lens=list(lens),size=list(size),cut=cut*factor,bg=bg))
    for name,ang,dt in [('room',1.06,20.0),('top',1.569,18.4),('oblique',.68,20.0)]:
        p=overview(center,ang,dt)
        p[:,3]*=factor
        add(name,p,[1420,1420,720,560],[1440,1120],2.5,.958)
        views[-1]['distance']=dt
    for i in [0,15,21,33,35,39,48,51,63,69,73]:
        K=k[i]
        intr=np.array([K[0,0],K[1,1],K[0,2],K[1,2]])*(960/w)
        add(f'cam{i}',pose[i],intr,[960,600])
        if i in (15,35,63):
            p=pose[i].copy()
            p[:3,3]+=factor*(.12*p[:3,0]+.055*p[:3,2])
            add(f'offset{i}',p,intr,[960,600])
    lines=[]
    for v in views:
        lines.append(' '.join(map(str,[v['name'],*v['size'],*v['lens'],factor*.075,v['cut'],v['bg'],*np.array(v['mat']).flatten()])))
    (preview/'views.txt').write_text('\n'.join(lines)+'\n')
    subprocess.run([renderer.resolve(),(out/'gaussians.ply').resolve(),'views.txt'],cwd=preview,check=True)
    for v in views:
        img=preview/(v['name']+'.ppm')
        with Image.open(img) as src:
            src.save(img.with_suffix('.jpg'),quality=94,subsampling=0)
        img.unlink()
    rawinfo={'count':len(raw),'views':views,'unit':factor,'resolution':[w,h],'frames':len(pose)}
    export_interactive(raw,points,center,factor,ok,rawinfo,preview)

def export_interactive(raw,points,center,factor,ok,rawinfo,preview):
    # Sampling by size alone loses entire nearby desks. Give the smaller splats a chance too.
    alpha=1/(1+np.exp(-np.clip(raw['opacity'],-20,20)))
    rng=np.random.default_rng(76)
    weight=np.sqrt(alpha)*np.exp(.15*(raw['scale_0']+raw['scale_1']+raw['scale_2']))
    score=-rng.exponential(size=len(raw))/np.maximum(weight,1e-9)
    valid=ok&np.isfinite(score)&(np.linalg.norm(points-center,axis=1)<16)
    ids=np.flatnonzero(valid)
    limit=1600000
    if len(ids)>limit:
        ids=np.sort(ids[np.argpartition(score[ids],-limit)[-limit:]])
    count=len(ids)
    print('interactive subset',count,flush=True)
    rawinfo['subset']=count
    (preview/'views.json').write_text(json.dumps(rawinfo))
    buf=np.empty((count,8),np.float32)
    buf[:,:3]=points[ids]*factor
    buf[:,3:6]=np.exp(np.stack([raw[f'scale_{i}'][ids] for i in range(3)],1))
    u=buf.view(np.uint8).reshape(-1,32)
    u[:,24:27]=np.clip((.5+.2820947918*np.stack([raw[f'f_dc_{i}'][ids] for i in range(3)],1))*255+.5,0,255)
    u[:,27]=alpha[ids]*255+.5
    u[:,28:32]=np.clip(128+127*np.stack([raw[f'rot_{i}'][ids] for i in range(4)],1),0,255)
    buf.tofile(preview/'room.splat')

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

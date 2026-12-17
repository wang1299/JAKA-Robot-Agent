"""Pack the overlapping metric Gaussian blocks for streaming. No replacement of SLAM or RGB-D."""
from pathlib import Path
import argparse
import json
import hashlib
import time
import numpy as np
from PIL import Image
from plyfile import PlyData


def read(p):
    return json.loads(p.read_bytes())


def best(cells, score):
    # The atlas spans < 100 m. Preserve a single representative per 3-D voxel.
    x,y,z = cells.astype(np.int64).T
    if np.max(np.abs(cells))>=8192:
        raise ValueError("Outside compact grid")
    code = ((x+8192)<<28) | ((y+8192)<<14) | (z+8192)
    # Stable ties and a bounded 16 bit quality key.
    order = np.argsort((code<<16) | (65535-np.clip(score*10000,0,65535).astype('int64')),kind='stable')
    return order[np.r_[True,np.diff(code[order])!=0]]


def gather(rows,names):
    return np.column_stack([rows[name] for name in names])


def select(folder,block,atlas,cameras,grid):
    info=read(folder/(block['name']+'.json'))
    raw=PlyData.read(folder/info['path']/'gaussians.ply')['vertex'].data
    s=info['scale']
    pos=gather(raw,'xyz')/s + np.array(block['origin'],np.float32)
    scale=np.exp(gather(raw,['scale_0','scale_1','scale_2']))/s
    opacity=1/(1+np.exp(-np.clip(raw['opacity'],-20,20)))
    rgb=np.clip(.5+.28209479*gather(raw,['f_dc_0','f_dc_1','f_dc_2']),0,1)
    quat=gather(raw,['rot_0','rot_1','rot_2','rot_3'])
    poses=np.asarray([cameras[j]['pose'] for j in block['ids']],np.float32)
    finite=np.isfinite(np.c_[pos,scale,opacity,rgb,quat]).all(1)
    keep=np.flatnonzero(finite & (opacity>.105) & (pos[:,2]>-.24) & (pos[:,2]<4.1) &
          (scale.max(1)<.135) & (np.abs(pos[:,:2]-poses[:,:2,3].mean(0)).max(1)<14))
    ids=keep[best(np.floor(pos[keep]/grid),opacity[keep]-.4*scale[keep].max(1))]
    xyz=pos[ids]
    distance=np.full(len(xyz),np.inf,dtype=np.float32)
    matches=np.zeros(len(xyz),np.int16)
    conflicts=np.zeros_like(matches)
    for j,T in zip(block['ids'],poses):
        cam=cameras[j]
        K=cam['K']
        cp=(xyz-T[:3,3])@T[:3,:3]
        x,y,z=cp.T
        np.minimum(distance,np.sum(cp*cp,axis=1),out=distance)
        zu=np.maximum(z,.1)
        u=np.rint(x*K[0][0]/zu+K[0][2]).astype(int)
        v=np.rint(y*K[1][1]/zu+K[1][2]).astype(int)
        with Image.open(atlas/'depth'/(Path(cam['image']).stem+'.png')) as image:
            d=np.asarray(image)
        idx=np.flatnonzero((z>.28)&(z<5.6)&(u>3)&(u<d.shape[1]-4)&(v>3)&(v<d.shape[0]-4))
        depth=d[v[idx],u[idx]]*.001
        valid=(depth>.28)&(depth<5.6)
        matches[idx]+=valid & (abs(depth-z[idx])<.10+.035*z[idx])
        conflicts[idx]+=valid & (depth-z[idx]>.19+.055*z[idx])
    dist=np.sqrt(distance)
    mask=(dist<8.5)&(dist>.22)&((matches>0)|(conflicts<2)) & ((opacity[ids]>.21)|(matches>0))
    quality = opacity[ids]+.38*np.minimum(matches,4)-.18*np.minimum(conflicts,3)+.07*np.maximum(0,8-dist)
    sel=ids[mask]
    return np.c_[pos[sel],scale[sel],opacity[sel],rgb[sel],quat[sel],quality[mask]].astype('f4'),len(raw)


def encode(p,grid):
    # 16 B: unsigned XYZ in 2 mm units, logarithmic scales, RGBA, stereographic unit quaternion.
    n=len(p)
    pack=np.empty((n,16),dtype='uint8')
    xyz=np.rint(p[:,:3]*500+32768)
    if xyz.min()<0 or xyz.max()>65535: raise ValueError("coordinate overflow")
    pack[:,:6]=xyz.astype('<u2').view('u1').reshape(-1,6)
    radius=np.sqrt(p[:,3:6]**2+(.59*grid)**2)
    pack[:,6:9]=np.clip(np.round(128+np.log2(radius/.016)*24),0,255)
    pack[:,9:12]=np.round(p[:,7:10]*255)
    pack[:,12]=np.round(255*(1-(1-p[:,6])**1.5))
    q=p[:,10:14].copy()
    q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-10)
    q[q[:,0]<0]*=-1
    pack[:,13:16]=np.round(128+127*q[:,1:]/(1+q[:,:1]))
    return pack


def main(folder,output,atlas):
    meta=read(folder/'poses.json')
    scene=read(atlas/'scene.json')
    assert scene['coordinate']==meta['coordinate']
    output.mkdir(exist_ok=True)
    cameras=meta['cameras']
    tiles=[]
    report=[]
    for session,grid in [(1,.016),(0,.022)]:
        groups={}
        for block in meta['blocks']:
            if cameras[block['ids'][0]]['s']!=session: continue
            name=block['name']
            wait=time.monotonic()
            while not (folder/(name+'.json')).exists():
                if time.monotonic()-wait>600: raise TimeoutError(name)
                time.sleep(3)
            values,n=select(folder,block,atlas,cameras,grid)
            info=read(folder/(name+'.json'))
            print(name,n,'->',len(values),'kept',flush=True)
            report.append(dict(name=name,input=n,accepted=len(values),ids=block['ids'],**info))
            # Align tile borders to the voxel grid, so no duplicate voxel straddles two files.
            indices=np.floor(np.floor(values[:,:2]/grid)/round(4/grid)).astype(int)
            code=indices[:,0]*1024+indices[:,1]
            order=np.argsort(code)
            for part in np.split(order,np.flatnonzero(np.diff(code[order]))+1):
                if len(part): groups.setdefault(tuple(indices[part[0]].tolist()),[]).append(values[part])
        for key in sorted(groups):
            joined=np.concatenate(groups.pop(key))
            p=joined[best(np.floor(joined[:,:3]/grid),joined[:,14])]
            if len(p)<32:continue
            # Stable, uniform prefix for low detail while moving.
            np.random.default_rng(176).shuffle(p,axis=0)
            blob=encode(p,grid).tobytes()
            name=f't{len(tiles):04d}.bin'
            (output/name).write_bytes(blob)
            bounds=np.stack((p[:,:2].min(0),p[:,:2].max(0))).round(3)
            tiles.append(dict(name=name,s=session,n=len(p),box=bounds.tolist(),sha=hashlib.sha256(blob).hexdigest()))
        print('Session',session,'tiles',len(tiles),'cumulative',sum(t['n'] for t in tiles),flush=True)
    assert sorted({j for b in report for j in b['ids']})==list(range(289))
    (output/'audit.json').write_text(json.dumps(dict(blocks=report,coordinate=meta['coordinate'],tiles=tiles),indent=1))
    print('COMPLETE',sum(t['n'] for t in tiles),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--atlas',type=Path,default=Path('atlas'))
    main(**vars(a.parse_args()))

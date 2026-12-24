"""Build an independent, streamable walkthrough for the changed scan only."""
import math
import errno
import shutil
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from .common import read, write, require, sha
from jaka_robot.reconstruction.infinisplat.tour import pack


def blocks(n):
    require(n>=3,'漫游至少需要三帧')
    # Preserve the original camera groups and at least three shared views.
    for start in np.linspace(0,max(n-12,0),1+math.ceil(max(0,n-12)/9)).round().astype(int).tolist():
        yield start,list(range(start,min(start+12,n)))


def build(raw,dest):
    aligned=read(raw.parent/'aligned.json')
    rows=aligned['rows']
    info=aligned['info']
    k=info['camera']
    require((k['W'],k['H'])==(1280,800),'漫游标定分辨率不符')
    K=[[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1]]
    view=dest/'walk'
    view.mkdir(exist_ok=True)
    cameras=[]
    cams=[]
    grids=[]
    calibration=[]
    for i,r in enumerate(rows):
        p=r['pose_4x4']
        cameras.append(dict(id=i,pose=p,K=K,image=r['rgb_path']))
        cams.append([*[a[3] for a in p[:3]],math.atan2(p[1][2],p[0][2]),math.asin(np.clip(p[2][2],-1,1)),1,Path(r['rgb_path']).name])
        calibration.append([k['fx'],k['fy'],k['cx'],k['cy'],*[p[y][x] for x in range(3) for y in range(3)]])
        if i%8==0:
            buf=bytearray()
        with Image.open(raw/r['depth_path']) as im:
            d=np.asarray(im)[4::8,4::8]
            buf.extend(np.where((d>=300)&(d<6200),d,0).astype('<u2').tobytes())
        if i%8==7 or i==len(rows)-1:
            name=f'd{i//8:04d}a'
            write(view/(name+'.bin'),bytes(buf))
            grids.append(dict(id=name,sha=sha(buf)))
    tiles=[]
    n=len(rows)
    for start,ids in blocks(n):
        # New namespace prevents reuse of a 560x350 checkpoint on restart.
        name=f'native_{start:05d}'
        block=dest/'inputs'/name
        (block/'images').mkdir(parents=True,exist_ok=True)
        poses=np.array([cameras[i]['pose'] for i in ids])
        center=poses[:,:3,3].mean(0)
        poses[:,:3,3]-=center
        source=dict(num_cameras=len(ids),extrinsics=[],intrinsics=[])
        for i,p in zip(ids,poses):
            cid=f'{i:06d}'
            link=block/'images'/(cid+'.jpg')
            if not link.exists():
                rgb_source=raw/rows[i]['rgb_path']
                try:
                    os.link(rgb_source,link)
                except OSError as exc:
                    if exc.errno!=errno.EXDEV:
                        raise
                    tmp=link.with_suffix('.copy')
                    shutil.copyfile(rgb_source,tmp)
                    tmp.replace(link)
            source['extrinsics'].append(dict(camera_id=cid,matrix=p.tolist()))
            source['intrinsics'].append(dict(camera_id=cid,matrix=K))
        write(block/'prior_camera.json',source)
        if not (dest/(name+'.json')).exists():
            target=dest/'splats'
            subprocess.run([str(Path.home()/'gpu1'),'v3','--mode','pose','--input_path',str(block),
                            '--output_path',str(target),'--no_cam_align','--native-rgbd','--no_depth_rgb',
                            '--resolution','1280','800'],check=True,timeout=1500)
            path=target/name
            meta=read(path/'cameras.json')
            require(read(path/'run.json')['resolution']==[1288,812],'高斯推理尺寸异常')
            calibrated=np.array([e['matrix'] for e in meta['intrinsics']])
            expected=np.array(K,dtype=float)
            expected[:2,2]+=[4,6]
            require(calibrated.shape==(len(ids),3,3) and np.allclose(calibrated,expected,atol=1e-3),
                    '高斯推理内参与补边不符')
            pred=np.array([e['matrix'] for e in meta['extrinsics']])
            x,y=pred[:,:3,3],poses[:,:3,3]
            scale=float((x*y).sum()/max(1e-10,(y*y).sum()))
            require(scale>0 and np.max(abs(x/scale-y))<.002 and np.max(abs(pred[:,:3,:3]-poses[:,:3,:3]))<.002,
                    '高斯模型与采集轨迹不符')
            write(dest/(name+'.json'),dict(scale=scale,path=str(path.relative_to(dest)),resolution=[1280,800],
                                          padded=[1288,812],ids=ids))
        points,_=pack.select(dest,dict(name=name,ids=ids,origin=center),raw,cameras,.024)
        for part in np.array_split(points,max(1,math.ceil(len(points)/60000))):
            if len(part)<10:
                continue
            buf=pack.encode(part,.024).tobytes()
            tile=f't{len(tiles):04d}a'
            write(view/(tile+'.bin'),buf)
            tiles.append(dict(id=tile,n=len(part),b=[part[:,:2].min(0).tolist(),part[:,:2].max(0).tolist()],
                              s=1,lod=0,sha=sha(buf)))
    require(tiles,'没有可展示的高斯点')
    write(view/'view.json',dict(tiles=tiles,cams=cams,grids=grids,calibration=calibration,
                               resolution=[1280,800],coordinate=info['coordinate_frame_id']))


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))

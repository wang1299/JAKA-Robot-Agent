"""Optional pass over a longer baseline for the end of the corridor."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .build import read, verify
    from .pack import select, encode, best
else:
    from build import read, verify
    from pack import select, encode, best
import hashlib


def reinforce(folder):
    meta=read(folder/'poses.json')
    cameras=meta['cameras']
    ids=[183,187,191,194,196,198,200,202,203,204,205,206,207,208,210,212]
    name='end'
    src=folder/'inputs'/name
    (src/'images').mkdir(parents=True,exist_ok=True)
    origin=np.mean([cameras[i]['xyz'] for i in ids],axis=0)
    block=dict(ids=ids,name=name,origin=origin.tolist())
    doc=dict(num_cameras=len(ids),extrinsics=[],intrinsics=[])
    for i in ids:
        cam=cameras[i]
        p=np.array(cam['pose'])
        p[:3,3]-=origin
        key=f'{i:06d}'
        target=src/'images'/(key+'.jpg')
        if not target.exists():
            target.symlink_to((Path('atlas')/cam['image']).resolve(strict=True))
        doc['extrinsics'].append(dict(camera_id=key,matrix=p.tolist()))
        doc['intrinsics'].append(dict(camera_id=key,matrix=cam['K']))
    (src/'prior_camera.json').write_text(json.dumps(doc))
    flag=folder/(name+'.json')
    if not flag.exists():
        with (folder/'end.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('infer_lowmem.py')),
                            '--mode','pose','--input_path',str(src),'--output_path',str(folder/'gs-896'),
                            '--no_cam_align','--resolution','896','560'],stdout=log,stderr=subprocess.STDOUT,
                            check=True,timeout=240)
        flag.write_text(json.dumps(verify(folder,block,folder/'gs-896'/name)))
    info=read(flag)
    points,n=select(folder,block,Path('atlas'),cameras,.022)
    print('Accepted',len(points),'of',n)
    # Only fill previously unrepresented cells at the far end, leaving prior tiles intact.
    points=points[points[:,1]<-13]
    out=folder/'extra'
    out.mkdir(exist_ok=True)
    source=folder/'web'
    audit=read(source/'audit.json')
    known=[]
    for tile in audit['tiles']:
        if tile['box'][0][1]<-12.9:
            xyz=np.fromfile(source/tile['name'],dtype='<u2').reshape(-1,8)[:,:3]
            known.append((xyz.astype(float)-32768)/500)
    existing=np.concatenate(known)
    xyz=np.vstack((existing,points[:,:3]))
    key=best(np.floor(xyz/.022),np.r_[np.full(len(existing),6.5),points[:,14]])
    new=points[key[key>=len(existing)]-len(existing)]
    if len(new)<50000:
        raise RuntimeError("Not enough new support")
    audit['blocks'].append(dict(**block,input=n,accepted=len(points),**info))
    np.random.default_rng(221).shuffle(new,axis=0)
    cells=np.floor(new[:,:2]/4)
    for k in np.unique(cells,axis=0):
        part=new[(cells==k).all(axis=1)]
        if len(part)<32: continue
        buf=encode(part,.022).tobytes()
        title=f"t{len(audit['tiles']):04d}.bin"
        (out/title).write_bytes(buf)
        box=np.stack((part[:,:2].min(0),part[:,:2].max(0))).round(3)
        audit['tiles'].append(dict(name=title,s=0,n=len(part),box=box.tolist(),sha=hashlib.sha256(buf).hexdigest()))
    (out/'audit.json').write_text(json.dumps(audit,indent=1))
    print("Added",len(new))

if __name__=='__main__':
    reinforce(Path(sys.argv[1]))

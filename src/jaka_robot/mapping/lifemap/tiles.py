"""Content-addressed local cloud tiles in the base survey's metric coordinates."""
import numpy as np
from PIL import Image

from .common import sha, write, digest, require


def groups(points):
    cells=np.floor(points[:,:2]/3).astype(int)
    code=cells[:,0]*65536+cells[:,1]
    order=np.argsort(code)
    for part in np.split(order,np.flatnonzero(np.diff(code[order]))+1):
        if len(part):
            yield '%d_%d'%tuple(cells[part[0]]),part


def store(folder,points,colors,model):
    q=np.rint((points-model['origin'])@model['axes']/model['unit_m'])
    require(np.isfinite(q).all() and np.abs(q).max()<=32767,'超出点云坐标范围，请新建场景')
    data=q.astype('<i2').tobytes()+colors.astype('u1').tobytes()
    tag=sha(data)
    if not (folder/tag).exists():
        write(folder/tag,data)
    return dict(sha256=tag,vertices=len(points))


def decode(buf,model):
    require(len(buf)%9==0,'点云长度无效')
    n=len(buf)//9
    q=np.frombuffer(buf,'<i2',3*n).reshape(-1,3)
    c=np.frombuffer(buf,'u1',offset=6*n).reshape(-1,3)
    return (q*model['unit_m'])@np.array(model['axes']).T+model['origin'],c


def initial(base,folder,model):
    raw=(base/'cloud.bin').read_bytes()
    require(sha(raw)==model['sha256'] and len(raw)==model['vertices']*9,'基线点云与场景不一致')
    xyz,c=decode(raw,model)
    return {key:store(folder,xyz[ix],c[ix],model) for key,ix in groups(xyz)}


def visible_free(points,raw,aligned,t):
    # Retire a point only after several valid, unobstructed depth rays crossed it.
    votes=np.zeros(len(points),np.int32)
    k=aligned['info']['camera']
    for row in aligned['rows'][::max(1,len(aligned['rows'])//12)]:
        pose=t@np.asarray(row['pose_4x4'])
        p=(points-pose[:3,3])@pose[:3,:3]
        x,y,z=p.T
        u=np.rint(k['cx']+k['fx']*x/np.maximum(z,.2)).astype(int)
        v=np.rint(k['cy']+k['fy']*y/np.maximum(z,.2)).astype(int)
        i=np.flatnonzero((u>3)&(v>3)&(u<k['W']-4)&(v<k['H']-4)&(z>.4)&(z<4.5))
        if not len(i):
            continue
        with Image.open(raw/row['depth_path']) as im:
            depth=np.asarray(im)
        vals=np.stack([depth[v[i]+a,u[i]+b] for a,b in [(0,0),(3,3),(3,-3),(-3,-3),(-3,3)]])
        votes[i]+=((vals>(z[i]+.16)*1000)&(vals<5500)).all(axis=0)
    return votes>=3


def update(previous,folder,model,raw,aligned,tiles,t):
    result=dict(previous)
    touched={}
    for link in tiles:
        file=aligned.parent/link['key']
        require(digest(file)==link['sha'],'增量点云校验失败')
        a=np.fromfile(file,dtype='<f4').reshape(-1,6)
        a[:,:3]=a[:,:3]@t[:3,:3].T+t[:3,3]
        for key,ix in groups(a):
            touched.setdefault(key,[]).append(a[ix])
    from .common import read
    meta=read(aligned)
    for key,parts in touched.items():
        if key in previous:
            old=previous[key]['sha256']
            b=(folder/old).read_bytes()
            require(sha(b)==old,'旧点云分块校验失败')
            xyz,rgb=decode(b,model)
            keep=~visible_free(xyz,raw,meta,t)
            parts.append(np.c_[xyz[keep],rgb[keep]])
        a=np.concatenate(parts)
        _,i=np.unique(np.floor(a[:,:3]/model['spacing_m']).astype(np.int32),axis=0,return_index=True)
        result[key]=store(folder,a[i,:3],a[i,3:],model)
    return result

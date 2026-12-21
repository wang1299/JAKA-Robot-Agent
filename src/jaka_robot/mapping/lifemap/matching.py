"""Registration and conservative cross-scan association. All changes need review."""
import math
import re

import numpy as np
from PIL import Image

from .common import require, rows


def matrix(x,y,yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1]],float)


def registration(raw,aligned):
    old={r['frame_id']:r for r in rows(raw/'metadata.jsonl')}
    rel=[]
    for r in aligned['rows']:
        a=np.array(old[r['source_frame_id']]['pose_4x4'],float)
        b=np.array(r['pose_4x4'],float)
        require(a.shape==b.shape==(4,4) and np.isfinite([a,b]).all(),'采集位姿无效')
        rel.append(a@np.linalg.inv(b))
    yaw=math.atan2(np.median([t[1,0] for t in rel]),np.median([t[0,0] for t in rel]))
    t=matrix(*np.median(np.array(rel)[:,:2,3],axis=0),yaw)
    errors=[]
    for r in aligned['rows']:
        p=t@np.array(r['pose_4x4'])
        q=np.array(old[r['source_frame_id']]['pose_4x4'])
        errors.append(np.linalg.norm(p[:3,3]-q[:3,3]))
    return dict(transform=t.tolist(),error=round(float(np.percentile(errors,95)),3),
                yaw_error=round(float(np.percentile([abs(math.remainder(math.atan2(a[1,0],a[0,0])-yaw,2*math.pi)) for a in rel],95)*180/math.pi),2))


def landmarks(pairs):
    p=np.asarray(pairs,float)
    require(p.ndim==3 and 2<=len(p)<=12 and p.shape[1:]==(2,2) and np.isfinite(p).all(),'请选取至少两对地标')
    a,b=p[:,0],p[:,1]
    x=a-a.mean(0)
    y=b-b.mean(0)
    require(np.linalg.norm(a[0]-a[1])>=1.5,'两个地标应至少相距 1.5 米')
    yaw=math.atan2((x[:,0]*y[:,1]-x[:,1]*y[:,0]).sum(),(x*y).sum())
    t=matrix(0,0,yaw)
    t[:2,3]=b.mean(0)-t[:2,:2]@a.mean(0)
    require(np.max(np.linalg.norm(a@t[:2,:2].T+t[:2,3]-b,axis=1))<=.18,'地标配准残差超过 18 厘米')
    return t


def project(t,p):
    return (t[:3,:3]@list(p)+t[:3,3]).tolist()


def category(value):
    text=(value.get('label') or value.get('name','')).lower().strip()
    for pattern,kind in [(r'cup|bottle|tumbler|flask|水瓶|杯','cup'),(r'chair|椅','chair'),
                         (r'desk|table|桌|茶几','table'),(r'mouse|鼠标','mouse'),(r'plant|shrub|灌木|盆栽','plant')]:
        if re.search(pattern,text):
            return kind
    return text


def appearance(path,box):
    if not box or not path.is_file():
        return None
    with Image.open(path) as im:
        x,y,r,b=box
        if min(r-x,b-y)<6:
            return None
        im=im.crop((max(x,0),max(y,0),min(r,im.width),min(b,im.height))).convert('RGB').resize((16,16))
        pixels=np.asarray(im).reshape(-1,3)//32
        return np.bincount(pixels.astype(int)@[64,8,1],minlength=512)/len(pixels)


def see_through(raw,aligned,t,items):
    # Count only clearly observed, unoccluded locations. Missing depth is not absence.
    k=aligned['info']['camera']
    votes={}
    for row in aligned['rows']:
        pose=np.linalg.inv(t@np.array(row['pose_4x4']))
        depth=None
        for obj in items:
            if len(obj['xyz'])<3 or len(votes.get(obj['uid'],[]))>=4:
                continue
            x,y,z=project(pose,obj['xyz'])
            if not .45<z<4:
                continue
            u,v=round(k['fx']*x/z+k['cx']),round(k['fy']*y/z+k['cy'])
            r=max(7,round(k['fx']*.055/z))
            if not r<u<k['W']-r or not r<v<k['H']-r:
                continue
            if depth is None:
                with Image.open(raw/row['depth_path']) as img:
                    depth=np.asarray(img)
            patch=depth[v-r:v+r,u-r:u+r]
            if np.mean((patch>(z+.25)*1000)&(patch<5500))>.90:
                votes.setdefault(obj['uid'],[]).append(dict(frame=row['frame_id'],box=[u-r,v-r,u+r,v+r]))
    return votes


def propose(objects,incoming,t,raw,aligned,photo):
    result=[]
    reserved=set()
    pool=[o for o in objects if len(o.get('xyz') or [])==3]
    features={}
    observations=[]
    for obj in incoming:
        if len(obj.get('xyz') or [])!=3 or not obj['evidence']:
            continue
        new=dict(obj,xyz=project(t,obj['xyz']))
        observations.append(new)
        candidates=[]
        e=obj['evidence'][0]
        a=appearance(raw/aligned['rows'][e['frame']]['rgb_path'],e['box'])
        for old in pool:
            if category(new)!=category(old) or old['uid'] in reserved:
                continue
            d=math.dist(old['xyz'],new['xyz'])
            similarity=0
            if old['evidence'] and a is not None:
                if old['uid'] not in features:
                    f=old['evidence'][0]
                    features[old['uid']]=appearance(photo(f['frame']),f['box'])
                b=features[old['uid']]
                if b is not None:
                    similarity=float(np.minimum(a,b).sum())
            if d<.45 or (d<15 and similarity>=.72):
                candidates.append((round(d,3),round(similarity,3),old['uid']))
        candidates.sort(key=lambda c:(c[0]>.45,c[0]-.45*c[1] if c[0]<=.45 else -c[1]))
        kind='new'
        target=None
        if candidates:
            d,sim,uid=candidates[0]
            if len(candidates)>1 and (abs(d-candidates[1][0])<.12 or (d>.45 and sim-candidates[1][1]<.1)):
                kind='uncertain'
            else:
                target=uid
                reserved.add(uid)
                kind='seen' if d<.22 else 'moved'
        result.append(dict(kind=kind,target=target,item=new,alternatives=candidates[:5],
                           weak=len({e['frame'] for e in new['evidence']})<2))
    unmatched=[o for o in pool if o['uid'] not in reserved and
               not any(math.dist(n['xyz'],o['xyz'])<.36 for n in observations)]
    votes=see_through(raw,aligned,t,unmatched)
    for old in unmatched:
        found=votes.get(old['uid'],[])
        if len(found)>=3:
            eyes=[np.array(aligned['rows'][v['frame']]['pose_4x4'])[:3,3] for v in found]
            if max(np.linalg.norm(a-b) for a in eyes for b in eyes)>.15:
                result.append(dict(kind='missing',target=old['uid'],item=dict(old,evidence=found),
                                   alternatives=[],weak=False))
    return result

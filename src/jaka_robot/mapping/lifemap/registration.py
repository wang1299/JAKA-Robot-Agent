"""Estimate an SE(2) overlay independently of chassis localization drift.

The original trajectory errors stay immutable. Only propose a manual overlay
when the trajectory guard fails. Never touch navigation or its coordinate frame.
"""
import math

import numpy as np
from PIL import Image

from .common import digest, read, rows, require
from .matching import matrix


def walls(path, plan):
    with Image.open(path) as im:
        y, x = np.nonzero(np.asarray(im.convert("L")) < 60)
        h = im.height
    r = float(plan["resolution"])
    origin = plan["origin"] if "origin" in plan else [plan["origin_x"], plan["origin_y"]]
    points = np.column_stack((x+.5, h-y-.5))*r + origin
    return points[::max(1, len(points)//120000)]


def project(xy, p):
    t = matrix(*p)
    return xy @ t[:2, :2].T + t[:2, 3]


def _coverage(path, plan, points):
    """Freeze the overlap at the initial transform, independent of the fit."""
    from scipy.ndimage import maximum_filter
    with Image.open(path) as im:
        pixels = np.asarray(im.convert('L'))
    r = float(plan['resolution'])
    origin = np.array([plan['origin_x'], plan['origin_y']])
    x,y = np.floor((points-origin)/r).astype(int).T
    y = len(pixels)-1-y
    valid = (x>=0)&(y>=0)&(x<pixels.shape[1])&(y<len(pixels))
    mask = np.zeros(len(x),bool)
    if valid.any():
        # Account for quantization and initial pose error at the boundary. Gray
        # unknown cells outside surveyed space cannot constrain a new wall.
        margin = math.ceil(.30/r)
        x0,y0 = max(0,x[valid].min()-margin), max(0,y[valid].min()-margin)
        patch = pixels[y0:y[valid].max()+margin+1,x0:x[valid].max()+margin+1]
        known = maximum_filter((patch<60)|(patch>=250), size=2*margin+1)
        mask[valid] = known[y[valid]-y0,x[valid]-x0]
    return mask


def _refine(tree, points, prior):
    # Search a bounded neighbourhood around the *scan centre*. Rotating about
    # the world origin introduces an artificial translation for distant scans.
    mid = np.median(points,axis=0)
    anchor = project(mid,prior)
    sample = points[::max(1,len(points)//450)]
    def cost(p, data):
        ds = tree.query(project(data,p), distance_upper_bound=.36)[0]
        return np.minimum(ds,.36).mean()
    def candidates():
        yield prior
        for delta in np.deg2rad([-4,-2,0,2,4]):
            yaw=prior[2]+delta
            shift=anchor-project(mid,[0,0,yaw])
            for dx in (-.16,0,.16):
                for dy in (-.16,0,.16):
                    yield np.array([shift[0]+dx,shift[1]+dy,yaw])
    p=min(candidates(),key=lambda v:cost(v,sample))
    for limit in [.42]*7+[.24]*8+[.16]*12:
        ds,idx=tree.query(project(points,p),distance_upper_bound=limit)
        kept=ds<limit
        if kept.sum()<32:
            break
        a,b=points[kept],tree.data[idx[kept]]
        # A decreasing robust scale suppresses unmatched furniture and transient returns.
        weight=np.exp(-.5*(ds[kept]/(limit*.65))**2)
        weight/=weight.sum()
        u,v=weight@a,weight@b
        cov=((a-u)*weight[:,None]).T@(b-v)
        yaw=math.atan2(cov[0,1]-cov[1,0],np.trace(cov))
        p=np.r_[v-project(u,[0,0,yaw]),yaw]
    return p


def fit(old, new, ref, src, initial, coverage=None):
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    require(len(src)>=15 and min(len(old),len(new))>=80, "墙线或轨迹不足，请手动选择地标")
    xy, target = src[:, :2, 3], ref[:, :2, 3]
    rel = ref[:, :3, :3] @ src[:, :3, :3].transpose(0,2,1)
    angles = np.arctan2(rel[:,1,0],rel[:,0,0])
    seed = np.array([*initial[:2,3],math.atan2(initial[1,0],initial[0,0])])
    def residual(p):
        delta = project(xy,p)-target
        return np.c_[delta,1.4*np.arctan2(np.sin(angles-p[2]),np.cos(angles-p[2]))].ravel()
    prior = least_squares(residual,seed,loss="cauchy",f_scale=.12).x
    stable = (np.linalg.norm(project(xy,prior)-target,axis=1)<.45) & (np.cos(angles-prior[2])>math.cos(math.radians(8)))
    require(stable.mean()>=.45, "稳定轨迹不足，请手动选择地标")
    tree = cKDTree(old)
    # Reserve whole spatial cells for scoring, not just adjacent pixels.
    new = new[::max(1,len(new)//9000)]
    cells = np.floor(new/.5).astype(int)
    hold = (cells[:,0]+3*cells[:,1])%5==0
    known = coverage(project(new,seed)) if coverage else np.ones(len(new),bool)
    train, check = new[~hold & known],new[hold]
    shared = known[hold]
    require(shared.sum()>=24, "旧图有效覆盖不足，请手动配准")
    require(len(check)>=24 and len(train)>=50, "墙线分布不足")
    def score(p):
        distances=tree.query(project(check,p))[0]
        return float(np.mean(np.minimum(distances,.36))),float(np.mean(distances<.15))
    start = score(seed)
    p=_refine(tree,train,prior)
    def train_score(v):
        return np.minimum(tree.query(project(train,v))[0],.36).mean()
    p=min([seed,prior,p],key=train_score)
    end=score(p)
    require(end[1]>.30 and np.linalg.norm(p[:2]-prior[:2])<.6 and
            math.cos(p[2]-prior[2])>math.cos(.14), "参考墙体匹配不足，请手动配准")
    # The hold-out region and denominator are the same before and after.
    d0=tree.query(project(check[shared],seed))[0]
    d1=tree.query(project(check[shared],p))[0]
    supported=check[shared][d1<.15]
    # A single straight wall cannot constrain motion along its tangent.
    spread=np.linalg.eigvalsh(np.cov(supported.T))[0] if len(supported)>3 else 0
    qualified=bool(end[1]>=.5 and stable.mean()>=.6 and spread>.04 and
                   np.mean(d1<.15)>=.50 and np.median(d1)<=np.median(d0)+.01 and
                   np.mean(d1<.15)>=np.mean(d0<.15)-.01)
    return dict(transform=matrix(*p).tolist(), stable=int(stable.sum()), total=len(src),
                qualified=qualified, shared=int(shared.sum()),
                shared_before=round(float(100*np.mean(d0<.15)),1),
                shared_after=round(float(100*np.mean(d1<.15)),1),
                median_before_cm=round(float(np.median(d0)*100),2),
                median_cm=round(float(np.median(d1)*100),2),
                held=len(check),before=round(100*start[1],1),after=round(100*end[1],1),
                mean_cm=round(end[0]*100,1),shift_m=round(float(np.linalg.norm(p[:2]-seed[:2])),3),
                angle_deg=round(math.degrees(math.remainder(p[2]-seed[2],math.tau)),2))


def suggestion(store, batch, base):
    release=store.release(base)
    folder=store.batch(batch)
    new_map=folder/'map.png'
    ref_map=store.maps/release['raster']/'map.png'
    anchor=store.directory(batch)/'aligned.json'
    aligned=read(anchor)
    geo=aligned['registration']
    require(geo.get('verified'), "底盘参考图未验证，请手动选择地标")
    require(digest(ref_map)==store.original['plan']['revision'], "基线已更新，请选择同名地标")
    sources={r['frame_id']:r for r in rows(folder/'received_frames/metadata.jsonl')}
    ref=np.asarray([sources[r['source_frame_id']]['pose_4x4'] for r in aligned['rows']],float)
    src=np.asarray([r['pose_4x4'] for r in aligned['rows']],float)
    return fit(walls(ref_map,release['plan']),walls(new_map,read(folder/'manifest.json')['occupancy_grid']),
               ref,src,np.array(geo['transform'],float),
               lambda points:_coverage(ref_map,release['plan'],points))

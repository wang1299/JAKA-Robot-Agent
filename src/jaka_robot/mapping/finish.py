"""Occupancy display and conservative repairs. Never invent free space or bridge a doorway."""
from io import BytesIO
from functools import lru_cache
import math
import threading

import numpy as np
from PIL import Image

from jaka_robot.mapping.archive import png

_render_lock = threading.Lock()


def repair(raw, resolution, *, display=False):
    """Suppress single-ray fringes by metric width, keeping occupied pixels exactly."""
    if not .005 <= resolution <= .5:
        raise ValueError("不支持的地图分辨率")
    with Image.open(BytesIO(raw)) as src:
        if src.width * src.height > 20_000_000:
            raise ValueError("此图过大，请先分割地图")
        a = np.asarray(src.convert("L"))
    occupied = a <= 80
    free = a >= 235
    # Opening with a small square removes laser fans narrower than 22 cm. Preserve thin
    # observed passages adjacent to walls and every original obstacle.
    from scipy.ndimage import maximum_filter, minimum_filter, label
    radius = min(12, max(1, round(.11 / resolution)))
    width = radius * 2 + 1
    solid = maximum_filter(minimum_filter(free, size=width), size=width)
    near_wall = maximum_filter(occupied, size=width)
    keep = free & (solid | near_wall)
    # Never erase a very small survey just because it has no broad core.
    if keep.sum() < .65 * free.sum():
        keep = free
    if not display:
        fixed = a.copy()
        fixed[free & ~keep] = 205
        return png(Image.fromarray(fixed))
    # Presentation only. Group pinholes below 0.015 square metres into the
    # floor shading. Larger unexplored interiors stay grey, as do outside areas.
    grey = ~(keep | occupied)
    groups, count = label(grey)
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    tiny = sizes <= max(1, math.floor(.015 / resolution**2))
    tiny[0] = False
    for edge in (groups[0], groups[-1], groups[:, 0], groups[:, -1]):
        tiny[edge] = False
    floor = keep | tiny[groups]
    # Thin grey outline denotes the survey limit. It is not a black wall.
    out = np.full(a.shape, 225, dtype=np.uint8)
    out[floor] = 255
    out[~floor & maximum_filter(floor, size=3)] = 182
    out[occupied] = 28
    return png(Image.fromarray(out))


@lru_cache(maxsize=4)
def _finished(raw, resolution):
    return repair(raw, resolution, display=True)


def finished(raw, resolution):
    with _render_lock:
        return _finished(raw, resolution)


def survey_display(raw, resolution, xy_pixels, *, reference=None, object_pixels=()):
    """Prune excursions on the display layer using registered history and actual camera positions.

    A reference only limits unconfirmed extensions, never supplies wall/free pixels.
    Coordinates always refer to the input grid. No resampling or reorientation.
    """
    from scipy import ndimage as nd
    with Image.open(BytesIO(raw)) as image:
        if image.width * image.height > 16_000_000:
            return finished(raw,resolution), {"mode":"conservative"}
        a = np.asarray(image.convert("L"))
    wall, free = a<=80, a>=235
    x,y = np.asarray(xy_pixels).T.round().astype(int)
    if (np.any(x<0) or np.any(y<0) or np.any(x>=a.shape[1]) or np.any(y>=a.shape[0])
            or not np.all(free[y,x])):
        raise ValueError("轨迹与底图坐标不匹配，请检查原点和分辨率")
    prior = np.zeros_like(free)
    if reference:
        with Image.open(BytesIO(reference)) as img:
            b=np.asarray(img.convert("L"))
        if b.shape != a.shape or (b<80).sum() < 100:
            raise ValueError("底图尺寸或占据像素不匹配")
        overlap = float(np.mean(nd.maximum_filter(wall, size=5)[b<80]))
        if overlap < .78 or (free & (b>236)).sum() < (b>236).sum()*.9:
            raise ValueError("旧图与新图不一致，不能使用旧图轮廓约束")
        prior = (b>=235) | (b<80)
    def side(m):
        return 2*max(1,round(m/resolution))+1
    seeds=np.zeros_like(free)
    seeds[y,x]=True
    # Break thin fans at their neck, recover the free footprint of the visited
    # rooms, and keep their doorway to the existing survey.
    if reference:
        extra=free & ~nd.maximum_filter(prior,size=side(.08))
        # Use a Euclidean distance transform on the extension crop. Square
        # filters cut saw-teeth into diagonally scanned office walls.
        rect=nd.find_objects(extra.astype(np.uint8))[0] if extra.any() else (slice(0,0),)*2
        core=np.zeros_like(extra)
        if extra.any():
            core[rect]=nd.distance_transform_edt(extra[rect]) >= .60/resolution
        labels,n=nd.label(core)
        ids=np.unique(labels[nd.maximum_filter(seeds,size=side(.80))])
        valid=np.zeros(n+1, dtype=bool)
        valid[ids]=True
        valid[0]=False
        # Recover the wall returns between desk bays. The minimum-area
        # rectangle is a clip mask only, still intersected with live returns.
        from scipy.spatial import ConvexHull
        support=nd.maximum_filter(valid[labels],size=side(.72))
        for idx, region in enumerate(nd.find_objects(labels),1):
            if not valid[idx]:
                continue
            ys,xs=np.nonzero(labels[region]==idx)
            if len(xs)<40 or min(np.ptp(xs),np.ptp(ys))<4:
                continue
            points=np.stack((xs+region[1].start,ys+region[0].start),axis=-1)
            if np.linalg.matrix_rank(points-points.mean(0))<2:
                continue
            hull=points[ConvexHull(points).vertices]
            vectors=np.roll(hull,1,axis=0)-hull
            vectors=vectors/np.linalg.norm(vectors,axis=1)[:,None]
            axes=np.stack((vectors, vectors[:,::-1]*[-1,1]),axis=2)
            projected=hull@axes
            k=np.argmin(np.prod(np.ptp(projected,axis=1),axis=1))
            lo,hi=projected[k].min(0)-.92/resolution,projected[k].max(0)+.92/resolution
            if np.prod(hi-lo)>6*len(points):
                continue
            sy,sx=[slice(max(0,s.start-round(1.5/resolution)),min(n,s.stop+round(1.5/resolution)))
                   for s,n in zip(region,a.shape)]
            yy,xx=np.mgrid[sy,sx]
            uv=np.stack([xx,yy],axis=-1)@axes[k]
            support[sy,sx] |= np.all((uv>=lo)&(uv<=hi),axis=2)
        # The latest registered landmark centres protect small bays even
        # when objects occlude the wall at laser height.
        for col,row in np.rint(object_pixels).astype(int):
            if 0<=row<free.shape[0] and 0<=col<free.shape[1]:
                pad=round(.55/resolution)
                support[max(0,row-pad):row+pad+1,max(0,col-pad):col+pad+1]=True
        # Keep historically surveyed regions and the aperture between scans.
        zone = prior | (support & extra) | nd.maximum_filter(seeds,size=side(.60))
        zone = nd.minimum_filter(nd.maximum_filter(zone,size=side(.33)),size=side(.33))
    else:
        # Without a registered prior, crop only weak free-space runs far
        # beyond both the measured track and any obstacle support.
        zone = nd.maximum_filter(seeds,size=side(3.0)) | nd.maximum_filter(wall,size=side(1.25))
    # Retain only measured floor pixels. A grey outline closes the *display*
    # contour without claiming a wall at an unmeasured aperture.
    inside = free & zone
    width = side(.11)
    inside &= nd.maximum_filter(nd.minimum_filter(inside,size=width),size=width) | seeds
    inside |= free & seeds
    occupied = wall & nd.maximum_filter(inside,size=side(.14))
    # Preserve true measured bays along thin partitions.
    inside |= free & zone & nd.maximum_filter(occupied,size=side(.12))
    main = inside | occupied
    footprint = nd.minimum_filter(nd.maximum_filter(main,size=side(.10)),size=side(.10))
    edges = footprint & ~nd.minimum_filter(footprint,size=3)
    out=np.full_like(a,220)
    out[inside]=255
    out[edges]=138
    out[occupied]=20
    return png(Image.fromarray(out)), dict(mode="registered" if reference else "trajectory",
        before=int(free.sum()),display=int(inside.sum()),source_walls=int(wall.sum()),
        retained_walls=int(occupied.sum()),poses=len(x),kept_poses=int(inside[y,x].sum()),
        reference_wall_agreement=round(overlap,4) if reference else None)

"""Advisory checks on committed RGB-D pairs. No capture, motion or publication calls."""
from collections import Counter
import json
import math
import threading

import numpy as np

CELL = .4
MIN_DEPTH = 55
MIN_OVERLAP = 55


def focus(gray):
    import cv2
    small = cv2.resize(gray, (640, 400), interpolation=cv2.INTER_AREA)
    detail = float(cv2.Laplacian(small, cv2.CV_32F).var())
    energy = sum(float(cv2.Sobel(small, cv2.CV_32F, x, 1-x).var()) for x in (0, 1))
    # Few gradients on a blank wall cannot distinguish defocus from lack of texture.
    if energy < 180 or small.std() < 9:
        return 'texture', round(detail, 1)
    return ('blur' if detail < 34 or detail / energy < .018 else 'clear'), round(detail, 1)


def visibility(a, b):
    """Fraction of sampled valid surface points reprojection-consistent in b."""
    xyz, _, pose, _ = a
    _, depth, other, K = b
    if len(xyz) < 80:
        return None
    trans = np.linalg.solve(other, pose)
    view = xyz @ trans[:3, :3].T + trans[:3, 3]
    view = view[view[:, 2] > .1]
    uv = np.rint((view @ K.T)[:, :2] / view[:, 2:]).astype(int)
    u, v = uv.T
    ok = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    observed = depth[v[ok], u[ok]].astype(float) / 1000
    z = view[ok, 2]
    return np.count_nonzero((observed >= .3) & (observed < 6.2) &
                            (np.abs(observed-z) < .08+.055*z)) / len(xyz)


def inspect_pair(gray, depth, pose, intrinsics, previous=None):
    if gray is None or depth is None or depth.dtype != np.uint16 or gray.shape != depth.shape:
        raise ValueError('RGB-D pair invalid')
    state, detail = focus(gray)
    valid = (depth >= 300) & (depth < 6200)
    rate = round(100 * float(valid.mean()), 1)
    y, x = np.mgrid[8:depth.shape[0]:16, 8:depth.shape[1]:16]
    y, x = y[valid[y, x]], x[valid[y, x]]
    K = np.array(intrinsics, dtype=float, copy=True)
    P = np.array(pose, dtype=float, copy=True)
    if K.shape != (3,3) or P.shape != (4,4) or not np.isfinite(K).all() or not np.isfinite(P).all():
        raise ValueError('Invalid calibration')
    xyz = (np.c_[x,y,np.ones(len(x))] @ np.linalg.inv(K).T) * (depth[y, x, None] / 1000)
    current = xyz, depth, P, K
    overlap = turn = step = None
    flags = [] if state == 'clear' else [state]
    if rate < MIN_DEPTH:
        flags.append('depth')
    if previous is not None:
        old = previous[2]
        turn = round(math.degrees(math.acos(float(np.clip(old[:3,2] @ P[:3,2], -1, 1)))), 1)
        step = round(float(np.linalg.norm(P[:3,3]-old[:3,3])), 2)
        if rate >= 15:
            fractions = [visibility(previous,current),visibility(current,previous)]
            if None not in fractions:
                overlap = round(50 * sum(fractions), 1)
        if overlap is None:
            flags.append('uncertain')
        elif overlap < MIN_OVERLAP:
            flags.append('overlap')
        if turn > 25:
            flags.append('turn')
        if step > .45:
            flags.append('step')
    return dict(focus=state, detail=detail, valid=rate, overlap=overlap, turn=turn, step=step,
                flags=flags), current


def footprint(sample, extrinsic):
    """Conservative horizontal viewing sector, clipped to observed depth in each strip."""
    xyz, _, _, K = sample
    xyz = xyz[np.abs(xyz[:,1]) < .23*xyz[:,2]]
    t = np.asarray(extrinsic, dtype=float)
    if t.shape != (4,4) or not np.isfinite(t).all():
        raise ValueError('Invalid camera mount')
    if len(xyz) < 30:
        return np.empty((0,2))
    strip = np.floor((xyz[:,0]/xyz[:,2]*K[0,0]+K[0,2])/32).astype(int)
    beams = []
    for i in np.unique(strip):
        pts = xyz[strip==i]
        if len(pts) < 3:
            continue
        far = min(4., np.percentile(pts[:,2], 30))
        beams.append([np.median(pts[:,0]/pts[:,2])*far, 0., far])
    if not beams:
        return np.empty((0,2))
    offsets = np.asarray(beams) @ t[:2,:3].T
    cloud = t[:2,3] + offsets[:,None,:]*np.linspace(.04,1.,24)[None,:,None]
    return np.unique(np.round(cloud.reshape(-1,2),1),axis=0)


class Coverage:
    """Retain camera coverage relative to SLAM keyframes so loop closures move it too."""
    def __init__(self):
        self.samples = []
        self.seen = Counter()
        self.near = set()
        self.closures = None
        self.mapped = 0

    def extend(self, frames, closures, index, offset, points):
        from jaka_robot.mapping.slam.laser import compose, project
        self.samples.append((index,offset,points))
        if closures != self.closures:
            self.seen.clear()
            self.near.clear()
            self.mapped = 0
            self.closures = closures
        for anchor, relative, patch in self.samples[self.mapped:]:
            pose = compose(frames[anchor],relative)
            x,y = np.floor(pose[:2]/CELL).astype(int)
            self.near.update((int(x+i),int(y+j)) for i in range(-8,9) for j in range(-8,9)
                             if 4 <= i*i+j*j <= 64)
            cells = np.floor(project(pose,patch)/CELL).astype(int)
            self.seen.update(set(map(tuple,cells.tolist())))
        self.mapped = len(self.samples)

    def gaps(self, grid):
        if not grid or self.mapped < 3:
            return []
        # Only suggest actual free cells close to this scan, never unexplored space beyond walls.
        groups = {}
        for x,y in sorted(self.near):
            if (x,y) in self.seen:
                continue
            a,b = (x+.5)*CELL,(y+.5)*CELL
            if grid.cells.get(grid.cell(a,b),0) > -2:
                continue
            groups.setdefault((x//3,y//3),[]).append((a,b))
        candidates = []
        for points in groups.values():
            if len(points) < 4:
                continue
            centre = np.mean(points,axis=0)
            p = min(points,key=lambda xy:math.dist(xy,centre))
            candidates.append([round(p[0],2),round(p[1],2),len(points)])
        return sorted(candidates,key=lambda p:-p[2])[:24]


class Monitor:
    """One thread per active camera session. The acquisition counter is the queue."""
    def __init__(self, run, lock):
        self.run, self.lock = run, lock
        self.event = threading.Event()
        self.done = False
        self.count = 0
        self.previous = None
        self.coverage = Coverage()
        self.totals = Counter()
        self.thread = threading.Thread(target=self.process,daemon=True,name='rgbd-quality')

    def finish(self):
        self.done = True
        self.event.set()
        self.thread.join(timeout=5)

    def process(self):
        while True:
            self.event.wait()
            self.event.clear()
            with self.lock:
                total = self.run.photos
                closing = self.done
            while self.count < total:
                try:
                    result = self.check(self.count)
                except Exception as exc:
                    self.previous = None
                    result = dict(flags=['error'],error=type(exc).__name__)
                self.count += 1
                self.totals.update(result['flags'])
                result.update(frame=self.count, totals=dict(self.totals))
                try:
                    with (self.run.root/'quality.jsonl').open('a',encoding='utf8') as f:
                        f.write(json.dumps(result,allow_nan=False)+'\n')
                except OSError:
                    result['log_error'] = True
                with self.lock:
                    self.run.quality = result
            if closing:
                break

    def check(self, index):
        import cv2
        from jaka_robot.mapping.slam.laser import relative
        run = self.run
        dataset = run.dataset
        # Dataset atomically replaces the index only after all image files are committed.
        with dataset.metadata.open('rb') as stream:
            stream.seek(max(0, stream.seek(0,2)-8192))
            row = json.loads(stream.readlines()[-1])
        if row['frame_id'] != index:
            row = dataset.rows()[index]
        evidence = dataset.evidence_for(row)
        if (evidence['frame_id'] != row['frame_id'] or evidence['depth_unit'] != 'millimeter'
                or evidence['alignment'] != 'depth_to_color'
                or evidence['effective_intrinsics_k'] != evidence['aligned_depth_intrinsics_k']):
            raise ValueError('RGB-D evidence mismatch')
        rgb = cv2.imread(str(dataset.frame_path(row,'rgb')),cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(str(dataset.frame_path(row,'depth')),cv2.IMREAD_UNCHANGED)
        result, self.previous = inspect_pair(rgb,depth,row['pose_4x4'],evidence['effective_intrinsics_k'],self.previous)
        patch = footprint(self.previous,evidence['t_camera_to_body'])
        if result['focus'] == 'blur':
            patch = np.empty((0,2))
        with self.lock:
            odom = run.pose_at(row['timestamp'])
            frames = [k.pose.copy() for k in run.slam.keyframes]
            grid = run.grid
            closures = run.slam.closures
            if odom is None or not frames or run.slam.resume_seed is not None:
                result['flags'].append('pose')
                return result
            anchor = len(frames)-1
            offset = relative(run.slam.keyframes[anchor].odom,odom)
        self.coverage.extend(frames,closures,anchor,offset,patch)
        result.update(gaps=self.coverage.gaps(grid),mapped=self.coverage.mapped,closures=closures)
        return result

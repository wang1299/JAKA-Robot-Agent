"""Online 2D laser SLAM with local scan matching and a sparse pose graph."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from jaka_robot.mapping.slam.occupancy import OccupancyGrid


def wrap(angle):
    return math.remainder(float(angle), math.tau)


def compose(base, displacement):
    x, y, angle = base
    dx, dy, da = displacement
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array((x + cosine * dx - sine * dy, y + sine * dx + cosine * dy, wrap(angle + da)))


def relative(base, target):
    x, y, angle = base
    dx, dy = target[0] - x, target[1] - y
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array((cosine * dx + sine * dy, -sine * dx + cosine * dy, wrap(target[2] - angle)))


def project(pose, points):
    x, y, angle = pose
    cosine, sine = math.cos(angle), math.sin(angle)
    return points @ np.array(((cosine, sine), (-sine, cosine))) + (x, y)


def voxel_sample(points, resolution, limit):
    if not len(points):
        return np.empty((0, 2))
    indices = np.unique(np.floor(points / resolution).astype(np.int32), axis=0, return_index=True)[1]
    if len(indices) > limit:
        indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]
    return points[indices]


@dataclass
class Match:
    pose: np.ndarray
    overlap: float
    error: float
    observable: bool


class Reference:
    def __init__(self, points):
        self.points = points
        self.tree = cKDTree(self.points)
        neighbors = self.points[self.tree.query(self.points, k=6)[1]]
        centered = neighbors - neighbors.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered)
        eigenvalues, axes = np.linalg.eigh(cov)
        self.normals = axes[:, :, 0]
        self.linear = (eigenvalues[:, 1] > 2 * eigenvalues[:, 0]) & (eigenvalues[:, 1] > .0005)

    def quality(self, estimate, points, limit):
        locations = project(estimate, points)
        distances, indexes = self.tree.query(locations)
        mask = (distances < limit) & self.linear[indexes]
        return locations, distances, indexes, mask

    def align(self, points, prior, *, closure=False):
        estimate = prior.copy()
        tolerance = .42 if closure else .33
        prior_weight = np.array((.004, .004, .008) if closure else (.09, .09, .13))
        if closure:
            best = math.inf
            for dx, dy, angle in product((-.60, -.30, 0., .30, .60),
                                         (-.60, -.30, 0., .30, .60),
                                         (-.16, 0., .16)):
                guess = prior + (dx, dy, angle)
                distances, _ = self.tree.query(project(guess, points))
                score = np.minimum(distances, .32).mean() + .012 * math.hypot(dx, dy)
                if score < best:
                    best, estimate = score, guess
        observed = False
        for _ in range(10):
            actual, _, indexes, mask = self.quality(estimate, points, tolerance)
            if np.count_nonzero(mask) < 16:
                break
            positions = actual[mask]
            nearest = indexes[mask]
            normals = self.normals[nearest]
            delta = positions - estimate[:2]
            residual = np.einsum("ij,ij->i", normals, positions - self.points[nearest])
            jacobian = np.column_stack((normals, delta[:, 0] * normals[:, 1] - delta[:, 1] * normals[:, 0]))
            weights = np.minimum(1., .085 / np.maximum(np.abs(residual), 1e-9))
            normal = jacobian.T @ (jacobian * weights[:, None]) / len(residual)
            observed = np.linalg.eigvalsh(normal)[0] >= .045
            drift = estimate - prior
            drift[2] = wrap(drift[2])
            rhs = -(jacobian.T @ (residual * weights) / len(residual) + prior_weight * drift)
            correction = np.linalg.solve(normal + np.diag(prior_weight), rhs)
            correction = np.clip(correction, (-.24, -.24, -.12), (.24, .24, .12))
            estimate += correction
            estimate[2] = wrap(estimate[2])
            if np.linalg.norm(correction) < .001:
                break
        _, distances, _, mask = self.quality(estimate, points, .14 if closure else .20)
        error = float(np.median(distances[mask])) if np.any(mask) else math.inf
        return Match(estimate, float(mask.mean()), error, observed)


@dataclass
class Keyframe:
    stamp: float
    pose: np.ndarray
    odom: np.ndarray
    origin: tuple
    rays: tuple
    points: np.ndarray
    distance: float


@dataclass
class Constraint:
    first: int
    last: int
    displacement: np.ndarray
    sigma: tuple


class LaserSlam:
    def __init__(self, resolution=.05, *, loop_radius=1.35, precise=False):
        self.loop_radius = loop_radius
        self.precise = precise
        self.grid = OccupancyGrid(resolution)
        self.keyframes = []
        self.constraints = []
        self.reference = None
        self.current = self.current_odom = None
        self.frames = self.matches = self.closures = 0
        self.last_loop_at = -12
        self.overlap = None
        self.tracking = "waiting"
        self.resume_seed = None
        self.resume_reference = None

    def prepare_resume(self, seed):
        seed = np.asarray(seed, dtype=float)
        frames = sorted(self.keyframes, key=lambda frame: np.linalg.norm(frame.pose[:2] - seed[:2]))
        nearby = [frame for frame in frames[:6] if np.linalg.norm(frame.pose[:2] - seed[:2]) <= 3.]
        reference = self._make_reference(nearby) if nearby else None
        if reference is None:
            raise ValueError("续扫起点附近没有足够的历史激光特征")
        self.resume_seed, self.resume_reference = seed, reference
        self.tracking = "waiting_for_anchor"

    def project_odometry(self, odom):
        if self.current is None:
            return np.asarray(odom)
        return compose(self.current, relative(self.current_odom, odom))

    def summary(self):
        return {"tracking": self.tracking, "scans": self.frames, "matches": self.matches,
                "keyframes": len(self.keyframes), "loop_closures": self.closures,
                "overlap": round(self.overlap, 3) if self.overlap is not None else None}

    def feed(self, stamp, odom, origin, rays):
        odom = np.asarray(odom, dtype=float)
        hits = np.array([(origin[0] + distance * math.cos(angle),
                          origin[1] + distance * math.sin(angle))
                         for angle, distance, hit in rays if hit and distance <= self.grid.max_ray_m])
        if len(hits) < 20:
            self.tracking = "insufficient"
            self.overlap = None
            return
        self.frames += 1
        cloud = voxel_sample(hits, .05, 380) if self.precise else voxel_sample(hits, .07, 235)
        if self.resume_seed is not None:
            self.tracking = "waiting_for_anchor"
            if len(cloud) >= 24:
                result = self.resume_reference.align(cloud, self.resume_seed, closure=True)
                shift = relative(self.resume_seed, result.pose)
                self.overlap = result.overlap
                if (result.observable and result.overlap >= .68 and result.error <= .075
                        and np.linalg.norm(shift[:2]) <= .70 and abs(shift[2]) <= .35):
                    self.resume_seed = self.resume_reference = None
                    self.current, self.current_odom = result.pose, odom
                    self.tracking = "matched"
                    self.matches += 1
                    self._insert(stamp, odom, origin, tuple(rays), cloud, True, continuous=False)
            return
        prior = self.project_odometry(odom)
        estimate, matched = prior, False
        if len(cloud) >= 16 and self.reference is not None:
            result = self.reference.align(cloud, prior)
            self.overlap = result.overlap
            adjustment = relative(prior, result.pose)
            if (result.overlap >= .45 and result.error <= .115
                    and np.linalg.norm(adjustment[:2]) <= .38 and abs(adjustment[2]) <= .24):
                estimate = result.pose
                self.matches += 1
                matched = True
        self.current_odom, self.current = odom, estimate
        self.tracking = "matched" if matched else "odometry" if self.keyframes else "initializing"
        if not self.keyframes or self._needs_keyframe(odom):
            self._insert(stamp, odom, origin, tuple(rays), cloud, matched)

    def _needs_keyframe(self, odom):
        moved = relative(self.keyframes[-1].odom, odom)
        return np.linalg.norm(moved[:2]) >= .16 or abs(moved[2]) >= .12

    def _make_reference(self, frames):
        points = np.concatenate([project(frame.pose, frame.points) for frame in frames])
        points = voxel_sample(points, .065, 2200)
        return Reference(points) if len(points) >= 20 else None

    def _insert(self, stamp, odom, origin, rays, points, matched, *, continuous=True):
        last = len(self.keyframes)
        distance = 0.
        if self.keyframes:
            previous = self.keyframes[-1]
            distance = previous.distance
            if continuous:
                distance += np.linalg.norm(odom[:2] - previous.odom[:2])
            sigma = (.065, .065, .075) if matched else (.17, .17, .15)
            self.constraints.append(Constraint(last - 1, last, relative(previous.pose, self.current), sigma))
        keyframe = Keyframe(stamp, self.current.copy(), odom, origin, rays, points, float(distance))
        self.keyframes.append(keyframe)
        if self._close_loop(keyframe):
            self.current = keyframe.pose
            self.grid = self._rebuild_grid()
        else:
            self._integrate(self.grid, keyframe)
        self.reference = self._make_reference(self.keyframes[-6:])

    @staticmethod
    def _integrate(grid, frame):
        origin = tuple(project(frame.pose, np.asarray([frame.origin]))[0])
        grid.integrate(origin, ((angle + frame.pose[2], distance, hit)
                               for angle, distance, hit in frame.rays))

    def _rebuild_grid(self):
        grid = OccupancyGrid(self.grid.resolution)
        for frame in self.keyframes:
            self._integrate(grid, frame)
        grid.revision = self.grid.revision + 1
        return grid

    def _close_loop(self, frame):
        last = len(self.keyframes) - 1
        if (last < 12 or last - self.last_loop_at < 8 or last % 3 != 0
                or len(frame.points) < 24 or frame.distance - self.keyframes[0].distance < 4.0):
            return False
        candidates = []
        for index, reference in enumerate(self.keyframes[:last-11]):
            delta = relative(reference.pose, frame.pose)
            distance = np.linalg.norm(delta[:2])
            if frame.distance - reference.distance >= 4.0 and distance <= self.loop_radius and abs(delta[2]) <= .75:
                candidates.append((distance, index))
        for _, index in sorted(candidates)[:3]:
            region = self.keyframes[max(0, index-2):index+3]
            reference = self._make_reference(region)
            if reference is None:
                continue
            match = reference.align(frame.points, frame.pose, closure=True)
            change = relative(frame.pose, match.pose)
            if (match.observable and match.overlap >= .68 and match.error <= .075
                    and .025 <= np.linalg.norm(change) <= 1.15 and abs(change[2]) <= .40):
                edge = Constraint(index, last, relative(self.keyframes[index].pose, match.pose),
                                  (.042, .042, .055))
                self.constraints.append(edge)
                if self._optimize():
                    self.closures += 1
                    self.last_loop_at = last
                    return True
                self.constraints.pop()
        return False

    def _optimize(self):
        poses = np.stack([frame.pose for frame in self.keyframes])
        fixed = poses[0]
        first = np.array([edge.first for edge in self.constraints])
        last = np.array([edge.last for edge in self.constraints])
        measurements = np.stack([edge.displacement for edge in self.constraints])
        sigma = np.array([edge.sigma for edge in self.constraints])
        sparsity = lil_matrix((len(first) * 3, (len(poses) - 1) * 3), dtype=bool)
        for row, (a, b) in enumerate(zip(first, last)):
            for index in (a, b):
                if index:
                    sparsity[3 * row:3 * row + 3, 3 * (index-1):3 * index] = True

        def residuals(flat):
            values = np.vstack((fixed, flat.reshape(-1, 3)))
            base, target = values[first], values[last]
            dx, dy, angle = (target - base).T
            cosine, sine = np.cos(base[:, 2]), np.sin(base[:, 2])
            relative_pose = np.column_stack((cosine * dx + sine * dy, -sine * dx + cosine * dy, angle))
            error = relative_pose - measurements
            error[:, 2] = (error[:, 2] + np.pi) % (2 * np.pi) - np.pi
            return (error / sigma).ravel()

        start = poses[1:].ravel()
        result = least_squares(residuals, start, jac_sparsity=sparsity.tocsr(), loss="linear", max_nfev=24)
        updated = result.x.reshape(-1, 3)
        error = residuals(start)
        if (not np.isfinite(updated).all() or result.cost >= error @ error / 2
                or np.max(np.linalg.norm(updated[:, :2] - poses[1:, :2], axis=1)) > 1.4):
            return False
        for frame, estimate in zip(self.keyframes[1:], updated):
            frame.pose = estimate.copy()
            frame.pose[2] = wrap(estimate[2])
        return True

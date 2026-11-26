"""Bi-RRT for the orthogonal snake in a 3-D voxel map (port of snake3d_birrt_plan.m).

Unknown voxels are always blocked; known vein is blocked unless
allow_known_vein (the fallback pass). Instead of MATLAB error() calls the
endpoint failures return status 'endpoint_rejected' with the same message
text, so vpass_birrt_3d_step can classify them exactly as before.
"""
import math

import numpy as np

from .collision import BodyChecker
from .kinematics import quat_slerp


def config_distance(a, b, L):
    rot = 2 * math.acos(min(1.0, abs(float(a[3:7] @ b[3:7]))))
    jd = np.linalg.norm(a[7:] - b[7:])
    return math.sqrt(float(np.sum((a[:3] - b[:3]) ** 2)) + (L * rot) ** 2 + (L * jd) ** 2)


def config_distances(T, q, L):
    """Distances from every row of T (N,n) to q."""
    dots = np.minimum(1.0, np.abs(T[:, 3:7] @ q[3:7]))
    rot = 2 * np.arccos(dots)
    jd = np.linalg.norm(T[:, 7:] - q[7:], axis=1)
    return np.sqrt(np.sum((T[:, :3] - q[:3]) ** 2, axis=1) + (L * rot) ** 2 + (L * jd) ** 2)


def interpolate(a, b, t):
    """Interpolated states for every t (1-D) -> (len(t), n)."""
    t = np.atleast_1d(np.asarray(t, float))
    Q = a[None] + (b - a)[None] * t[:, None]
    Q[:, 3:7] = quat_slerp(a[3:7], b[3:7], t)
    return Q


class _Tree:
    def __init__(self, q, cap=512):
        self.q = np.zeros((cap, len(q)))
        self.parent = np.zeros(cap, int)
        self.n = 0
        self.add(q, -1)

    def add(self, q, parent):
        if self.n == len(self.q):
            self.q = np.vstack([self.q, np.zeros_like(self.q)])
            self.parent = np.concatenate([self.parent, np.zeros_like(self.parent)])
        self.q[self.n] = q
        self.parent[self.n] = parent
        self.n += 1
        return self.n - 1

    def path(self, idx):
        ids = [idx]
        while self.parent[ids[0]] >= 0:
            ids.insert(0, self.parent[ids[0]])
        return self.q[ids].copy()


class BiRRT:
    def __init__(self, observed, cfg, allow_known_vein=False, rng=None):
        self.cfg = cfg
        self.map = observed
        self.chk = BodyChecker(observed, cfg, allow_known_vein)
        self.allow = bool(allow_known_vein)
        self.L = float(cfg['linkLengthCells'])
        self.res = float(cfg['edgeResolution'])
        self.step = float(cfg['rrtStep'])
        self.rng = rng if rng is not None else np.random.default_rng(int(cfg.get('randomSeed', 1)))

    # --- collision along an edge ------------------------------------------
    def edge_free(self, a, b, chunk=12):
        n = max(1, int(math.ceil(config_distance(a, b, self.L) / self.res)))
        t = np.arange(n + 1) / n
        for i in range(0, n + 1, chunk):
            if not np.all(self.chk.poses_free(interpolate(a, b, t[i:i + chunk]))):
                return False
        return True

    def interpolate_path(self, a, b):
        n = max(1, int(math.ceil(config_distance(a, b, self.L) / self.res)))
        return interpolate(a, b, np.arange(n + 1) / n)

    # --- tree operations ---------------------------------------------------
    def _extend(self, T, q):
        d = config_distances(T.q[:T.n], q, self.L)
        nearest = int(np.argmin(d))
        ln = d[nearest]
        if ln < 1e-9:
            return nearest, 'reached'
        q_near = T.q[nearest].copy()
        q_new = interpolate(q_near, q, [min(1.0, self.step / ln)])[0]
        if not self.edge_free(q_near, q_new):
            return nearest, 'trapped'
        idx = T.add(q_new, nearest)
        if config_distance(q_new, q, self.L) < self.step and self.edge_free(q_new, q):
            idx = T.add(q, idx)
            return idx, 'reached'
        return idx, 'advanced'

    def _connect(self, T, q):
        idx = 0
        for _ in range(int(math.ceil(2 / self.step)) + 2):
            idx, s = self._extend(T, q)
            if s == 'trapped':
                return idx, 'trapped'
            if s == 'reached':
                return idx, 'reached'
        return idx, 'trapped'

    def _random_q(self, nr, nc, nz):
        r = self.rng
        xyz = [1 + (nc - 1) * r.random(), 1 + (nr - 1) * r.random(), 1 + (nz - 1) * r.random()]
        quat = r.standard_normal(4)
        quat /= np.linalg.norm(quat)
        joints = (2 * r.random(int(self.cfg['nModules']) - 1) - 1) * float(self.cfg['maxJointAngle'])
        return np.concatenate([xyz, quat, joints])

    def bi_rrt(self, q_start, q_goal):
        Ta, Tb = _Tree(q_start), _Tree(q_goal)
        swapped = False
        nr, nc, nz = self.map.shape
        for _ in range(int(self.cfg['maxRRTIterations'])):
            if self.rng.random() < float(self.cfg['goalBias']):
                q_rand = Tb.q[0].copy()
            else:
                q_rand = self._random_q(nr, nc, nz)
            ia, status = self._extend(Ta, q_rand)
            if status != 'trapped':
                ib, sb = self._connect(Tb, Ta.q[ia].copy())
                if sb == 'reached':
                    pA, pB = Ta.path(ia), Tb.path(ib)
                    if not swapped:
                        return np.vstack([pA, pB[:-1][::-1]]), True
                    return np.vstack([pB, pA[:-1][::-1]]), True
            Ta, Tb = Tb, Ta
            swapped = not swapped
        return None, False


def _outside_vein(v, thr, allow):
    if not np.isfinite(v):
        return False
    return True if allow else v >= thr


def plan(observed, start_q, goal_q, start_voxel, goal_voxel, cfg,
         allow_known_vein=False, rng=None):
    """snake3d_birrt_plan with cfg.observedMap given.

    Returns dict(status, message, pathQ). status is 'success', 'rrt_failed'
    or 'endpoint_rejected' (MATLAB raised an error in that case)."""
    thr = float(cfg['veinThreshold'])
    sv = np.asarray(start_voxel, int)
    gv = np.asarray(goal_voxel, int)
    sz = np.array(observed.shape)
    for v in (sv, gv):
        if np.any(v < 1) or np.any(v > sz):
            return dict(status='endpoint_rejected', pathQ=None,
                        message='Voxel coordinates must be integer [row column slice] inside the volume.')
    if not _outside_vein(observed[tuple(sv - 1)], thr, allow_known_vein):
        return dict(status='endpoint_rejected', pathQ=None,
                    message='Start voxel is inside the vein or unknown (outside requires value >= %.3g).' % thr)
    if not _outside_vein(observed[tuple(gv - 1)], thr, allow_known_vein):
        return dict(status='endpoint_rejected', pathQ=None,
                    message='Goal voxel is inside the vein or unknown (outside requires value >= %.3g).' % thr)
    q0 = np.array(start_q, float)
    q0[3:7] /= np.linalg.norm(q0[3:7])
    q1 = np.array(goal_q, float)
    q1[3:7] /= np.linalg.norm(q1[3:7])
    planner = BiRRT(observed, cfg, allow_known_vein, rng)
    if not planner.chk.pose_free(q0):
        return dict(status='endpoint_rejected', pathQ=None,
                    message='Initial articulated pose collides with %s.' % planner.chk.collision_cause(q0))
    if not planner.chk.pose_free(q1):
        return dict(status='endpoint_rejected', pathQ=None,
                    message='Goal articulated pose collides with %s.' % planner.chk.collision_cause(q1))
    if planner.edge_free(q0, q1):
        path, ok = planner.interpolate_path(q0, q1), True
    else:
        path, ok = planner.bi_rrt(q0, q1)
    if ok:
        return dict(status='success', pathQ=path,
                    message='Bi-RRT found a path with %d configurations.' % len(path))
    return dict(status='rrt_failed', pathQ=None,
                message='No connection found after %d Bi-RRT iterations.' % int(cfg['maxRRTIterations']))

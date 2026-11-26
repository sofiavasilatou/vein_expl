"""Body-versus-voxel-map checks shared by Bi-RRT and the exploration loop.

Vectorised versions of poseFree / footprintFree / poseCollisionCause
(snake3d_birrt_plan.m) and knownFreeBodyEdge (run_vpass_birrt_3d.m).
A voxel [r c z] is the cube centred at integer coordinates with side 1; a body
sample x=[x y z] touches it when the point-to-cube distance is <= bodyRadius.
"""
import math

import numpy as np

from .kinematics import fk_centers, mround


def classify(observed, thr):
    finite = np.isfinite(observed)
    vals = np.where(finite, observed, np.inf)
    vein = finite & (vals < thr)
    safe = finite & (vals >= thr)
    return safe, vein, ~finite


class BodyChecker:
    """Collision tests of the articulated body against an observed map."""

    def __init__(self, observed, cfg, allow_known_vein=False, resolution=None):
        self.cfg = cfg
        self.sz = np.array(observed.shape)
        self.rad = float(cfg['bodyRadiusCells'])
        self.res = float(cfg['edgeResolution'] if resolution is None else resolution)
        self.allow = bool(allow_known_vein)
        outside_free = bool(cfg.get('outsideMapIsFree', False))
        _, vein, unknown = classify(observed, float(cfg['veinThreshold']))
        self.pad = int(math.ceil(self.rad)) + 3
        p = self.pad
        self.oob = np.pad(np.zeros(observed.shape, bool), p, constant_values=True)
        self.unknown = np.pad(unknown, p, constant_values=False)
        self.vein = np.pad(vein, p, constant_values=False)
        blocked = self.unknown | (self.vein & (not self.allow))
        if not outside_free:
            blocked = blocked | self.oob
        self.blocked = blocked
        self.outside_free = outside_free
        self.W = int(math.ceil(2 * self.rad + 1)) + 2
        L = float(cfg['linkLengthCells'])
        self.ns = max(1, int(math.ceil(L / self.res - 1e-9)))

    # ---- geometry helpers -------------------------------------------------
    def link_samples(self, centers, ns=None):
        """centers (P,M,3) -> samples (P, M-1, ns+1, 3) along every link."""
        ns = self.ns if ns is None else ns
        t = (np.arange(ns + 1) / ns)[None, None, :, None]
        a = centers[:, :-1, None, :]
        b = centers[:, 1:, None, :]
        return a + t * (b - a)

    def _touched(self, pts):
        """Indices (padded) and touch-mask of voxels within bodyRadius of pts."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        W = self.W
        o = np.arange(W)
        # columns: axis order of the map is [row(y), col(x), slice(z)]
        coords = [pts[:, 1], pts[:, 0], pts[:, 2]]
        idx, dd = [], []
        for ax, v in enumerate(coords):
            lo = np.floor(v - self.rad - 0.5)
            cand = lo[:, None] + o[None, :]                     # (K,W) 1-based
            d = np.maximum(np.abs(v[:, None] - cand) - 0.5, 0.0)
            ii = np.clip(cand - 1 + self.pad, 0, self.blocked.shape[ax] - 1)
            idx.append(ii.astype(np.intp))
            dd.append(d)
        d2 = (dd[0][:, :, None, None] ** 2 + dd[1][:, None, :, None] ** 2
              + dd[2][:, None, None, :] ** 2)
        touch = d2 <= self.rad ** 2 + 1e-12
        I = (idx[0][:, :, None, None], idx[1][:, None, :, None],
             idx[2][:, None, None, :])
        return I, touch

    def points_free(self, pts):
        I, touch = self._touched(pts)
        return ~np.any(self.blocked[I] & touch, axis=(1, 2, 3))

    def self_collision(self, samples):
        """samples (P,L,S,3) -> bool (P,) for non-adjacent link contacts."""
        P, L, S, _ = samples.shape
        if L < 3 or self.rad <= 0:
            return np.zeros(P, bool)
        flat = samples.reshape(P, L * S, 3)
        lid = np.repeat(np.arange(L), S)
        pair = lid[None, :] >= lid[:, None] + 2
        d2 = np.sum((flat[:, :, None, :] - flat[:, None, :, :]) ** 2, axis=-1)
        return np.any((d2 < (2 * self.rad) ** 2) & pair[None], axis=(1, 2))

    # ---- planner tests ----------------------------------------------------
    def poses_free(self, Q):
        """poseFree for a batch of states (P,n) -> bool (P,)."""
        Q = np.atleast_2d(Q)
        centers = fk_centers(Q, self.cfg)
        if centers.ndim == 2:
            centers = centers[None]
        s = self.link_samples(centers)
        P = Q.shape[0]
        ok = self.points_free(s.reshape(-1, 3)).reshape(P, -1).all(axis=1)
        if np.any(ok):                      # self-collision only where still free
            ok[ok] = ~self.self_collision(s[ok])
        return ok

    def pose_free(self, q):
        return bool(self.poses_free(np.asarray(q)[None])[0])

    def collision_cause(self, q):
        """poseCollisionCause: names what the endpoint pose hits."""
        centers = fk_centers(np.asarray(q)[None], self.cfg)
        pts = self.link_samples(centers).reshape(-1, 3)
        I, touch = self._touched(pts)
        labels = []
        if not self.outside_free and np.any(self.oob[I] & touch):
            labels.append('map boundary')
        inside = ~self.oob[I]
        if np.any(self.unknown[I] & touch & inside):
            labels.append('unknown voxels')
        if (not self.allow) and np.any(self.vein[I] & touch & inside):
            labels.append('vein voxels')
        return ', '.join(labels) if labels else 'self-collision'


def known_free_body_edge(qA, qB, observed, cfg, allow_known_vein=False):
    """knownFreeBodyEdge: translate the base from qA to qB (orientation and
    joints of qA kept), checking every body sample against observed voxels.
    Returns (safe, reason, veinExposure)."""
    res = float(cfg['samplingCollisionResolution'])
    chk = BodyChecker(observed, cfg, allow_known_vein, resolution=res)
    qA = np.asarray(qA, float)
    qB = np.asarray(qB, float)
    dist = np.linalg.norm(qB[:3] - qA[:3])
    n_pose = max(1, int(math.ceil(dist / res)))
    t = (np.arange(n_pose + 1) / n_pose)[:, None]
    Q = qA[None] + (qB - qA)[None] * t
    Q[:, 3:7] = qA[3:7]
    centers = fk_centers(Q, cfg)
    s = chk.link_samples(centers)
    pts = s.reshape(-1, 3)
    I, touch = chk._touched(pts)
    inside = ~chk.oob[I]
    bad_oob = np.any(chk.oob[I] & touch, axis=(1, 2, 3))
    bad_unk = np.any(chk.unknown[I] & touch & inside, axis=(1, 2, 3))
    bad_vein = np.any(chk.vein[I] & touch & inside, axis=(1, 2, 3)) if not allow_known_vein \
        else np.zeros(len(pts), bool)
    bad = bad_oob | bad_unk | bad_vein
    if np.any(bad):
        k = int(np.argmax(bad))
        if bad_oob[k]:
            reason = 'sampling step reaches map boundary'
        elif bad_unk[k]:
            reason = 'sampling step enters unobserved voxels'
        else:
            reason = 'sampling step enters observed vein voxels'
        return False, reason, 0.0
    sz = np.array(observed.shape)
    v = mround(np.stack([pts[:, 1], pts[:, 0], pts[:, 2]], axis=1)).astype(int)
    ins = np.all((v >= 1) & (v <= sz), axis=1)
    vals = np.full(len(pts), np.nan)
    vals[ins] = observed[v[ins, 0] - 1, v[ins, 1] - 1, v[ins, 2] - 1]
    with np.errstate(invalid='ignore'):
        n_vein = np.count_nonzero(np.isfinite(vals) & (vals < cfg['veinThreshold']))
    return True, '', n_vein / max(len(pts), 1)


def mark_footprint(mask, xyz, radius):
    """markFootprint / markSensorFootprint: cube of half-width radius."""
    sz = mask.shape
    v = mround([xyz[1], xyz[0], xyz[2]]).astype(int)
    v = np.clip(v, 1, sz)
    r = max(0, int(mround(radius)))
    sl = tuple(slice(max(1, v[i] - r) - 1, min(sz[i], v[i] + r)) for i in range(3))
    mask[sl] = True
    return mask


def expected_sensor_gain(q, observed, cfg):
    sz = observed.shape
    seen = np.zeros(sz, bool)
    centers = fk_centers(q, cfg)
    for p in centers:
        mark_footprint(seen, p, cfg['bodyObservationRadius'])
    mark_footprint(seen, centers[-1], cfg['sensorRadius'])
    return int(np.count_nonzero(seen & ~np.isfinite(observed)))

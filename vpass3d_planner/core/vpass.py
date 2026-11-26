"""3-D VPASS frontier ranking (port of vpass3d_select_frontier.m).

Map rule: finite value < veinThreshold -> vein, finite >= threshold -> safe,
NaN -> unknown. A frontier is an unknown voxel with a 6-connected neighbour
that is safe and 26-connected reachable from the head. Its staging voxel is
the reachable safe 6-neighbour closest to the head.

stageCandidates rows: [row col slice score gain veinNeighbors]  (1-based)
stageFrontiers rows:  [row col slice]
frontiers rows:       [row col slice veinCount score gain]
The ordering is fully determined by the sort keys, so it matches MATLAB.
"""
import numpy as np
from scipy import ndimage

from .collision import classify

_OFF6 = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])
_K26 = np.ones((3, 3, 3), int)
_K26[1, 1, 1] = 0


def reachable_safe_mask(safe, start):
    """26-connected flood fill of safe voxels from start (1-based)."""
    s = tuple(int(v) - 1 for v in start)
    if not safe[s]:
        return np.zeros(safe.shape, bool)
    lab, _ = ndimage.label(safe, structure=np.ones((3, 3, 3), int))
    return lab == lab[s]


def box_count(mask, centers0, r):
    """Number of True voxels in the clipped cube of half-width r around each
    0-based centre (K,3)."""
    sz = np.array(mask.shape)
    I = np.zeros(tuple(sz + 1), np.int64)
    I[1:, 1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1).cumsum(2)
    lo = np.clip(centers0 - r, 0, sz - 1)
    hi = np.clip(centers0 + r, 0, sz - 1) + 1
    a0, b0, c0 = lo[:, 0], lo[:, 1], lo[:, 2]
    a1, b1, c1 = hi[:, 0], hi[:, 1], hi[:, 2]
    return (I[a1, b1, c1] - I[a0, b1, c1] - I[a1, b0, c1] - I[a1, b1, c0]
            + I[a0, b0, c1] + I[a0, b1, c0] + I[a1, b0, c0] - I[a0, b0, c0])


def select_frontier(observed, current_head, start_head=None, cfg=None):
    cfg = cfg or {}
    sz = np.array(observed.shape)
    cur = np.asarray(current_head, int)
    start = cur if start_head is None else np.asarray(start_head, int)
    anchor = cfg.get('vpassAnchorVoxel')
    anchor = start if anchor is None or len(anchor) == 0 else np.asarray(anchor, int)
    thr = float(cfg.get('veinThreshold', 20))
    layer_dim = int(cfg.get('vpassLayerDimension', 1))
    layer_w = float(cfg.get('vpassLayerWeight', 0))
    radius = int(cfg.get('sensorRadius', 1))
    w_gain = float(cfg.get('frontierGainReward', 0.5))
    w_exp = float(cfg.get('frontierExpansionReward', 0.1))
    w_dist = float(cfg.get('frontierDistanceWeight', 1))
    w_vein = float(cfg.get('veinFrontierReward', 5))

    safe, vein, unknown = classify(observed, thr)
    reachable = reachable_safe_mask(safe, cur)
    sr = safe & reachable
    stats = dict(unknownVoxels=int(unknown.sum()), reachableFrontiers=0,
                 veinAdjacentFrontiers=0, singleVeinNeighbor=0, retainedFrontiers=0)
    base = dict(safeMask=safe, unknownMask=unknown, reachableMask=reachable,
                frontierStats=stats)

    F = np.argwhere(unknown)                       # 0-based
    best_d2 = np.full(len(F), np.inf)
    best_s = np.zeros_like(F)
    cur0 = cur - 1
    for o in _OFF6:                                # MATLAB neighbour order
        nb = F + o
        valid = np.all((nb >= 0) & (nb < sz), axis=1)
        ok = np.zeros(len(F), bool)
        ok[valid] = sr[nb[valid, 0], nb[valid, 1], nb[valid, 2]]
        d2 = np.where(ok, np.sum((nb - cur0) ** 2, axis=1).astype(float), np.inf)
        better = d2 < best_d2                      # strict: first offset wins ties
        best_d2[better] = d2[better]
        best_s[better] = nb[better]
    keep = np.isfinite(best_d2)
    F, S = F[keep], best_s[keep]
    if len(F) == 0:
        out = dict(status='no_safe_frontier',
                   message='No unknown frontier has a reachable observed-safe staging voxel.',
                   selectedStageVoxel=None, selectedFrontierVoxel=None,
                   stageFrontiers=np.zeros((0, 3), int), stageCandidates=np.zeros((0, 6)),
                   frontiers=np.zeros((0, 6)))
        out.update(base)
        return out

    vein_count_map = ndimage.convolve(vein.astype(np.int32), _K26, mode='constant', cval=0)
    vc = vein_count_map[F[:, 0], F[:, 1], F[:, 2]].astype(float)
    stats['reachableFrontiers'] = int(len(F))
    stats['veinAdjacentFrontiers'] = int(np.count_nonzero(vc > 0))
    stats['singleVeinNeighbor'] = int(np.count_nonzero(vc == 1))
    stats['retainedFrontiers'] = int(len(F))

    f1 = (F + 1).astype(float)                     # 1-based like MATLAB
    s1 = S + 1
    d_start = np.linalg.norm(f1 - anchor, axis=1)
    d_cur = np.linalg.norm(f1 - cur, axis=1)
    gain = box_count(unknown, S, radius).astype(float)
    layer_pen = layer_w * np.abs(f1[:, layer_dim - 1] - anchor[layer_dim - 1])
    score = (w_dist * d_cur + layer_pen - w_vein * np.minimum(vc, 6)
             - w_gain * gain - w_exp * d_start)

    frontiers = np.column_stack([f1, vc, score, gain])
    o_f = np.lexsort((f1[:, 2], f1[:, 1], f1[:, 0], score, -gain, -vc))
    frontiers = frontiers[o_f]
    o_s = np.lexsort((f1[:, 2], f1[:, 1], f1[:, 0], s1[:, 2], s1[:, 1], s1[:, 0],
                      score, -gain, -vc))
    lin = np.ravel_multi_index((S[o_s, 0], S[o_s, 1], S[o_s, 2]), tuple(sz))
    _, first = np.unique(lin, return_index=True)
    sel = o_s[np.sort(first)]
    stage = np.column_stack([s1[sel], score[sel], gain[sel], vc[sel]])
    stage_front = f1[sel].astype(int)
    out = dict(status='frontier_found',
               message='Ranked safe staging nodes using 3-D VPASS deflection and layer-sweep costs.',
               selectedStageVoxel=stage[0, :3].astype(int),
               selectedFrontierVoxel=stage_front[0],
               stageCandidates=stage, stageFrontiers=stage_front, frontiers=frontiers)
    out.update(base)
    return out

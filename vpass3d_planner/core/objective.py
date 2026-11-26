"""Route scoring (port of snake3d_exploration_objective.m, the main version)."""
import math

import numpy as np

from .collision import mark_footprint
from .kinematics import fk_centers, mround


def _link_points(centers, step=0.25):
    """Samples every `step` along each link of one or more bodies -> (K,3)."""
    c = centers[None] if centers.ndim == 2 else centers
    pts = []
    for body in c:
        for a, b in zip(body[:-1], body[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / step - 1e-9)))
            t = (np.arange(n + 1) / n)[:, None]
            pts.append(a + t * (b - a))
    return np.vstack(pts)


def exploration_objective(observed, pathQ, cfg):
    pathQ = np.atleast_2d(np.asarray(pathQ, float))
    L = float(cfg['linkLengthCells'])
    thr = float(cfg['veinThreshold'])
    sz = observed.shape

    path_cost = 0.0
    for a, b in zip(pathQ[:-1], pathQ[1:]):
        dq = 2 * math.acos(min(1.0, abs(float(a[3:7] @ b[3:7])
                                        / (np.linalg.norm(a[3:7]) * np.linalg.norm(b[3:7])))))
        path_cost += math.sqrt(float(np.sum((a[:3] - b[:3]) ** 2)) + (L * dq) ** 2
                               + (L * np.linalg.norm(a[7:] - b[7:])) ** 2)

    bodies = fk_centers(pathQ, cfg)                       # (P,M,3)
    tip = bodies[-1, -1]
    start_tip = bodies[0, -1]
    init_q = cfg.get('initialQ')
    initial_tip = start_tip if init_q is None else fk_centers(np.asarray(init_q, float), cfg)[-1]

    predicted = np.zeros(sz, bool)
    for body in bodies:
        for p in body:
            mark_footprint(predicted, p, cfg['bodyObservationRadius'])
        mark_footprint(predicted, body[-1], cfg['sensorRadius'])
    expected_new = int(np.count_nonzero(predicted & ~np.isfinite(observed)))

    finite = np.isfinite(observed)
    with np.errstate(invalid='ignore'):
        vein = np.argwhere(finite & (observed < thr))
    if len(vein) == 0:
        clearance = math.inf
    else:
        vein_xyz = np.column_stack([vein[:, 1] + 1, vein[:, 0] + 1, vein[:, 2] + 1]).astype(float)
        samples = _link_points(bodies[-1])
        dmin = math.inf
        for s in samples:
            dmin = min(dmin, math.sqrt(float(np.min(np.sum((vein_xyz - s) ** 2, axis=1)))))
        clearance = max(0.0, dmin - float(cfg['bodyRadiusCells']))

    pts = _link_points(bodies)
    v = mround(np.column_stack([pts[:, 1], pts[:, 0], pts[:, 2]])).astype(int)
    ins = np.all((v >= 1) & (v <= np.array(sz)), axis=1)
    vals = np.full(len(pts), np.nan)
    vals[ins] = observed[v[ins, 0] - 1, v[ins, 1] - 1, v[ins, 2] - 1]
    with np.errstate(invalid='ignore'):
        exposure = np.count_nonzero(np.isfinite(vals) & (vals < thr)) / max(len(vals), 1)

    if math.isinf(clearance):
        normalized_clearance, approach = 1.0, 0.0
    else:
        normalized_clearance = clearance / (clearance + float(cfg['clearanceScale']))
        approach = math.exp(-max(0.0, clearance - float(cfg['targetVeinClearanceCells']))
                            / max(float(cfg['approachClearanceScale']), np.finfo(float).eps))
    denom = path_cost + float(cfg['pathCostOffset'])
    exploration_rate = expected_new / denom
    direction = np.asarray(cfg.get('forwardDirection', [0, 0, 0]), float).ravel()
    if np.linalg.norm(direction) < 1e-9:
        tg = bodies[0, -1] - bodies[0, -2]
        direction = np.array([tg[1], tg[0], tg[2]])
    if np.linalg.norm(direction) > 1e-9:
        direction = direction / np.linalg.norm(direction)
    disp = np.array([tip[1] - start_tip[1], tip[0] - start_tip[0], tip[2] - start_tip[2]])
    forward = max(0.0, float(disp @ direction))
    forward_rate = forward / denom
    departure = float(np.linalg.norm([tip[1] - initial_tip[1], tip[0] - initial_tip[0],
                                      tip[2] - initial_tip[2]]))
    departure_rate = departure / denom
    score = (float(cfg['explorationWeight']) * exploration_rate
             + float(cfg['forwardObjectiveWeight']) * forward_rate
             + float(cfg['departureObjectiveWeight']) * departure_rate
             + float(cfg['approachObjectiveWeight']) * approach
             - float(cfg['knownVeinTraversalWeight']) * exposure)
    return dict(score=score, expectedNewVoxels=expected_new, pathCost=path_cost,
                explorationRate=exploration_rate, veinClearance=clearance,
                normalizedClearance=normalized_clearance, veinApproachReward=approach,
                knownVeinExposure=exposure, forwardProgress=forward,
                forwardProgressRate=forward_rate, initialDeparture=departure,
                initialDepartureRate=departure_rate)

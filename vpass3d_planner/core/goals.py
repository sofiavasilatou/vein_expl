"""FK-consistent goal states at a head voxel (port of snake3d_goal_config_candidates.m)."""
import math

import numpy as np

from .kinematics import fk_centers, quat_multiply


def goal_config_candidates(head_voxel, current_q, cfg, max_candidates=math.inf):
    current_q = np.asarray(current_q, float)
    n_mod = int(cfg['nModules'])
    nj = n_mod - 1
    jmax = float(cfg['maxJointAngle'])
    hv = np.asarray(head_voxel, float)
    q0 = current_q[3:7] / np.linalg.norm(current_q[3:7])
    orientations = [q0]
    for ax in np.eye(3):
        for ang in (-math.pi / 2, math.pi / 2):
            dq = np.concatenate([[math.cos(ang / 2)], ax * math.sin(ang / 2)])
            q = quat_multiply(q0, dq)
            orientations.append(q / np.linalg.norm(q))
    u = np.arange(1, nj + 1) / (nj + 1)
    amp = 0.40 * jmax
    profiles = [current_q[7:], np.zeros(nj), amp * np.sin(math.pi * u),
                -amp * np.sin(math.pi * u), amp * np.ones(nj), -amp * np.ones(nj)]
    target = np.array([hv[1], hv[0], hv[2]])
    cands = [np.concatenate([np.zeros(3), quat, theta])
             for quat in orientations for theta in profiles
             if not np.any(np.abs(theta) > jmax + 1e-9)]
    if cands:
        C = np.array(cands)
        C[:, :3] = target - fk_centers(C, cfg)[:, -1, :]
        cands = list(C)
    keep = []
    for k, q in enumerate(cands):
        if k > 0 and np.any(np.linalg.norm(np.array(cands[:k]) - q, axis=1) < 1e-8):
            continue
        keep.append(q)
    out = np.array(keep) if keep else np.zeros((0, 7 + nj))
    if math.isfinite(max_candidates) and len(out) > max_candidates:
        out = out[:int(max_candidates)]
    return out

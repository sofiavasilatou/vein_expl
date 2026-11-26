"""3-D version of the 'inferred ore interior' used in the 2-D maps.

The planner never enters the ore on purpose, so its interior stays unknown.
An unknown pocket (6-connected) is inferred to be ore when it does not touch
the map border and at least `min_vein_fraction` of the measured voxels that
border it are ore (vein) voxels.
"""
import numpy as np
from scipy import ndimage

from .collision import classify

_FACE = ndimage.generate_binary_structure(3, 1)


def inferred_interior(observed, thr=20.0, min_vein_fraction=0.7, min_vein_border=3):
    safe, vein, unknown = classify(observed, thr)
    lab, n = ndimage.label(unknown, structure=_FACE)
    inferred = np.zeros(observed.shape, bool)
    if n == 0:
        return inferred
    border = np.zeros(observed.shape, bool)
    border[[0, -1], :, :] = border[:, [0, -1], :] = border[:, :, [0, -1]] = True
    touches_border = np.zeros(n + 1, bool)
    touches_border[np.unique(lab[border & unknown])] = True
    # count measured neighbours of each component through the 6 faces
    vein_cnt = np.zeros(n + 1)
    safe_cnt = np.zeros(n + 1)
    for ax in range(3):
        for sh in (1, -1):
            nb_lab = np.roll(lab, sh, axis=ax)
            valid = np.ones(lab.shape, bool)
            idx = [slice(None)] * 3
            idx[ax] = 0 if sh == 1 else -1
            valid[tuple(idx)] = False             # no wrap-around
            m = valid & (nb_lab > 0)
            vein_cnt += np.bincount(nb_lab[m & vein], minlength=n + 1)
            safe_cnt += np.bincount(nb_lab[m & safe], minlength=n + 1)
    tot = vein_cnt + safe_cnt
    ok = (~touches_border) & (vein_cnt >= min_vein_border) & (vein_cnt >= min_vein_fraction * np.maximum(tot, 1))
    ok[0] = False
    inferred = ok[lab]
    return inferred


def map_scores(observed, truth, thr=20.0, inferred=None):
    """Counts of measured / inferred ore and their accuracy against truth."""
    safe, vein, unknown = classify(observed, thr)
    t_ore = truth < thr
    out = dict(ore_total=int(t_ore.sum()), ore_measured=int((vein & t_ore).sum()),
               measured_voxels=int((~unknown).sum()),
               measured_accuracy=float(((vein == t_ore) & ~unknown).sum() / max((~unknown).sum(), 1)))
    surf = t_ore & ~ndimage.binary_erosion(t_ore, structure=_FACE, border_value=1)
    out['ore_surface_total'] = int(surf.sum())
    out['ore_surface_measured'] = int((surf & vein).sum())
    if inferred is not None:
        out['inferred_voxels'] = int(inferred.sum())
        out['inferred_correct'] = float(t_ore[inferred].mean()) if inferred.any() else float('nan')
        known_ore = vein | inferred
        out['ore_known_with_inferred'] = int((known_ore & t_ore).sum())
    return out

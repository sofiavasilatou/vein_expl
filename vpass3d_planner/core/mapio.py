"""Map loading and voxel <-> metre conversion.

Voxel-unit coordinates xyz = [col row slice] (1-based, voxel centres at
integers). World metres: world = origin + (xyz - 1) * voxel_size, so world x
follows the map columns, y the rows and z the slices.
"""
import os

import numpy as np


def load_map(path, variable='MS3D'):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        return np.load(path).astype(float)
    if ext == '.npz':
        return np.load(path)[variable].astype(float)
    from scipy.io import loadmat
    data = loadmat(path)
    if variable not in data:
        raise KeyError('Variable %s not found in %s' % (variable, path))
    m = np.asarray(data[variable], dtype=float)
    if m.ndim != 3:
        raise ValueError('Map variable must be a 3-D volume.')
    return m


def cells_to_world(xyz, voxel_size, origin):
    return np.asarray(origin, float) + (np.asarray(xyz, float) - 1.0) * float(voxel_size)


def world_to_cells(p, voxel_size, origin):
    return (np.asarray(p, float) - np.asarray(origin, float)) / float(voxel_size) + 1.0

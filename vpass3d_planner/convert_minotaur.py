#!/usr/bin/env python3
"""Convert the MINOTAUR environment (env.npz) into the MATLAB map format.

The output .mat has the same variables as MS_3D_synthetic.mat
(MS3D uint8: ore = 0 (< threshold), host = 20; veinMask; threshold;
oreMetadata), so it works with the MATLAB code AND with this package.

    ros2 run vpass3d_planner convert_minotaur ~/MinotaurEnvironment-main/data/env.npz
        [--factor 2] [--occ 0.5] [--out MS_3D_minotaur.mat]

env.npz arrays are indexed (x, y, z) on a cube [-1, 1]^3 (100^3 voxels).
They are averaged over factor^3 blocks (factor 2 -> 50^3) and reordered to
MATLAB's [row col slice] = [y x z], so voxel column = world x, row = world y,
slice = world z (up).
"""
import argparse

import numpy as np


def convert(env_path, factor=2, occ_threshold=0.5, block_fraction=0.5):
    d = np.load(env_path)
    occ = np.asarray(d['occupancy'], float) > occ_threshold
    n = occ.shape[0] // factor
    occ = occ[:n * factor, :n * factor, :n * factor]
    ore = occ.reshape(n, factor, n, factor, n, factor).mean(axis=(1, 3, 5)) >= block_fraction
    ore = np.transpose(ore, (1, 0, 2))           # (x,y,z) -> (row=y, col=x, slice=z)
    ms3d = np.where(ore, 0, 20).astype(np.uint8)
    return ms3d, ore.astype(np.uint8)


def suggest_start(ore, n_modules=12, clearance=3):
    """A host voxel `clearance` cells from the ore with room for the straight
    initial snake along -x (MATLAB starts the body along +x to the head)."""
    from scipy import ndimage
    ore = ore.astype(bool)
    dist = ndimage.distance_transform_edt(~ore)
    nr, nc, nz = ore.shape
    for r in range(5, nr - 5):
        for z in range(5, nz - 5):
            for c in range(n_modules + 2, nc - 5):
                body = slice(c - n_modules, c + 1)
                if (dist[r, c, z] == clearance and c + clearance < nc and ore[r, c + clearance, z]
                        and dist[r, body, z].min() >= 2):
                    return [r + 1, c + 1, z + 1]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('env', help='MINOTAUR env.npz')
    ap.add_argument('--factor', type=int, default=2, help='downsampling (2: 100^3 -> 50^3)')
    ap.add_argument('--occ', type=float, default=0.5, help='occupancy threshold for ore')
    ap.add_argument('--out', default='MS_3D_minotaur.mat')
    a = ap.parse_args()
    from scipy.io import savemat
    ms3d, mask = convert(a.env, a.factor, a.occ)
    start = suggest_start(mask)
    meta = dict(OreModel='minotaur', Complexity='env.npz occupancy>%g' % a.occ, Seed=0,
                N=ms3d.shape[0], L=int(mask.sum()), Threshold=20,
                Description='Ore cells are 0; safe host cells are 20. Converted from %s, '
                            'factor %d. Suggested startHeadVoxel %s' % (a.env, a.factor, start))
    savemat(a.out, dict(MS3D=ms3d, veinMask=mask, threshold=np.uint8(20), oreMetadata=meta),
            do_compression=True)
    print('Saved %s: size %s, ore voxels %d (%.1f%%)' % (a.out, ms3d.shape, mask.sum(), 100 * mask.mean()))
    print('Suggested startHeadVoxel [row col slice]: %s' % start)


if __name__ == '__main__':
    main()

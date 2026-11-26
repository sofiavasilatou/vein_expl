#!/usr/bin/env python3
"""Offline run, no ROS/Gazebo: the Python equivalent of DEMO_VPASS_BIRRT_3D_video.m.

    ros2 run vpass3d_planner run_offline                 # inside ROS
    python3 -m vpass3d_planner.run_offline --steps 200   # plain Python

Prints the same summary as the MATLAB demo, saves a results .npz and shows
the 3-D plot (plot_results.py).
"""
import argparse
import time

import numpy as np

from vpass3d_planner.core import load_map, make_config, run_offline
from vpass3d_planner.paths import data_file
from vpass3d_planner.results import print_summary, save_results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--map', default=None, help='.mat file (default: packaged MS_3D_synthetic.mat)')
    ap.add_argument('--minotaur', action='store_true',
                    help='use the packaged MS_3D_minotaur.mat with start voxel 8 21 15')
    ap.add_argument('--steps', type=int, default=None, help='maxMotionSteps (DEMO: 3000)')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--start', type=int, nargs=3, default=None, help='startHeadVoxel row col slice')
    ap.add_argument('--out', default=None, help='results .npz path')
    ap.add_argument('--stop-when-mapped', action='store_true',
                    help='stop when no reachable frontier touches measured ore (not in MATLAB)')
    ap.add_argument('--quiet', action='store_true', help='no per-replan lines')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()

    if a.minotaur:
        a.map = a.map or 'MS_3D_minotaur.mat'
        a.start = a.start or [8, 21, 15]
    cfg = make_config(dict(maxMotionSteps=a.steps, randomSeed=a.seed, startHeadVoxel=a.start,
                           stopWhenVeinMapped=True if a.stop_when_mapped else None))
    map_file = data_file(a.map or 'MS_3D_synthetic.mat')
    truth = load_map(map_file, cfg['mapVariable'])
    print('Map %s %s, vein voxels (<%g): %d' % (map_file, truth.shape, cfg['veinThreshold'],
                                                int(np.sum(truth < cfg['veinThreshold']))))
    t0 = time.time()

    def on_info(info, ex):
        if a.quiet:
            return
        m = info['move']
        print('[step %4d] %-18s cov %5.1f%%  head %s  stage %s  (%.0f s)' % (
            info['step'], m['status'], 100 * ex.n_observed() / truth.size,
            ex.head_voxel().tolist(),
            None if m['selectedStageVoxel'] is None else np.asarray(m['selectedStageVoxel']).tolist(),
            time.time() - t0), flush=True)

    result = run_offline(truth, cfg, on_info)
    print('Run time %.1f s' % (time.time() - t0))
    print_summary(result, verbose=not a.quiet)
    out = save_results(result, truth, a.out, map_file=map_file)
    print('Results saved to %s' % out)
    if not a.no_plot:
        from vpass3d_planner.plot_results import plot
        plot(out)


if __name__ == '__main__':
    main()

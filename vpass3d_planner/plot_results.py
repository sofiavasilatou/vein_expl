#!/usr/bin/env python3
"""3-D figure like DEMO_VPASS_BIRRT_3D_video.m, from a results .npz.

    ros2 run vpass3d_planner plot_results ~/vpass3d_results/vpass3d_XXXX.npz
    ... --video out.mp4   (needs ffmpeg; .gif works with pillow)
"""
import argparse
import glob
import os

import numpy as np


def plot(path, video=None, show=True):
    import matplotlib.pyplot as plt
    d = np.load(path, allow_pickle=True)
    truth = d['truth']
    thr = float(d['veinThreshold'])
    fig = plt.figure(figsize=(12.8, 7.2))
    ax = fig.add_subplot(111, projection='3d')
    out = np.argwhere(truth >= thr)[::4]
    ax.scatter(out[:, 1] + 1, out[:, 0] + 1, out[:, 2] + 1, s=1, c=[[0.78, 0.82, 0.84]],
               alpha=0.25, label='Outside vein (>=%g)' % thr)
    vein = np.argwhere(truth < thr)
    ax.scatter(vein[:, 1] + 1, vein[:, 0] + 1, vein[:, 2] + 1, s=4, c=[[0.82, 0.16, 0.16]],
               alpha=0.15, depthshade=False, label='Vein (<%g)' % thr)
    obs = d['observed']
    with np.errstate(invalid='ignore'):
        ov = np.argwhere(np.isfinite(obs) & (obs < thr))
    if len(ov):
        ax.scatter(ov[:, 1] + 1, ov[:, 0] + 1, ov[:, 2] + 1, s=14, facecolors='none',
                   edgecolors='k', linewidths=0.4, label='Vein voxels sensed')
    try:
        from vpass3d_planner.core.inference import inferred_interior
        inf = np.argwhere(inferred_interior(obs, thr))
        if len(inf):
            ax.scatter(inf[:, 1] + 1, inf[:, 0] + 1, inf[:, 2] + 1, s=6, c=[[1.0, 0.6, 0.1]],
                       alpha=0.5, label='Inferred ore interior')
    except Exception:
        pass
    h = d['estHead']
    true_h = d['trueHeadGazebo'] if 'trueHeadGazebo' in d.files else d['trueHead']
    line, = ax.plot(h[:, 0], h[:, 1], h[:, 2], 'b.-', lw=1.6, ms=5,
                    label='Localized estimated head path')
    if len(true_h) == len(h) and len(h) and np.max(np.abs(true_h - h)) > 1e-9:
        ax.plot(true_h[:, 0], true_h[:, 1], true_h[:, 2], 'k--', lw=1.0, label='True head path')
    st, fr = d['stageVoxels'], d['frontierVoxels']
    if len(st):
        ax.scatter(st[:, 1], st[:, 0], st[:, 2], s=30, c=[[0.1, 0.65, 0.2]], marker='D',
                   label='VPASS staging nodes')
    if len(fr):
        ax.scatter(fr[:, 1], fr[:, 0], fr[:, 2], s=40, c=[[1, 0.45, 0]], marker='x',
                   label='Selected frontiers')
    s0, s1 = d['startHeadVoxel'], d['finalHeadVoxel']
    ax.scatter([s0[1]], [s0[0]], [s0[2]], s=220, c='g', edgecolors='k', linewidths=1.5,
               depthshade=False, zorder=20, label='Start')
    ax.scatter([s1[1]], [s1[0]], [s1[2]], s=260, c='m', edgecolors='k', linewidths=1.5,
               depthshade=False, zorder=20, label='Final head')
    nz = truth.shape[2]
    for v, txt, col in ((s0, 'START', 'g'), (s1, 'END', 'm')):
        ax.plot([v[1], v[1]], [v[0], v[0]], [v[2], nz], ':', color=col, lw=1.5, zorder=20)
        ax.text(v[1], v[0], nz + 1, '%s [%d %d %d]' % (txt, v[0], v[1], v[2]), color=col,
                fontsize=11, fontweight='bold', zorder=21)
    ax.set_xlabel('Column / x')
    ax.set_ylabel('Row / y')
    ax.set_zlabel('Slice / z')
    nr, nc, nz = truth.shape
    ax.set_xlim(1, nc)
    ax.set_ylim(1, nr)
    ax.set_zlim(1, nz)
    try:
        ax.set_box_aspect((nc, nr, nz))
    except Exception:
        pass
    title = '3-D core VPASS + Bi-RRT; replan every %.1f voxel(s)\n%s, coverage %.1f%%' % (
        float(d['replanDistanceCells']), str(d['status']), 100 * float(d['coverage']))
    ax.set_title(title)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.tight_layout()
    png = os.path.splitext(path)[0] + '.png'
    fig.savefig(png, dpi=120)
    print('Figure saved to %s' % png)
    if video:
        from matplotlib import animation
        n = len(h)
        frames = np.unique(np.round(np.linspace(1, n, min(n, 600))).astype(int))

        def upd(k):
            line.set_data(h[:k, 0], h[:k, 1])
            line.set_3d_properties(h[:k, 2])
            ax.set_title('Localized estimated trajectory: pose %d / %d' % (k, n))
            return line,
        anim = animation.FuncAnimation(fig, upd, frames=frames, interval=33)
        writer = 'pillow' if video.lower().endswith('.gif') else 'ffmpeg'
        anim.save(video, writer=writer, fps=30)
        ax.set_title(title)
        print('Video saved to %s' % video)
    if len(true_h) == len(h) and len(h) > 1:
        vs = float(d['voxel_size']) if 'voxel_size' in d.files else 1.0
        err = np.linalg.norm(true_h - h, axis=1) * vs
        f2, ax2 = plt.subplots(figsize=(9, 3.5))
        ax2.plot(err, 'r-')
        ax2.set_xlabel('executed configuration')
        ax2.set_ylabel('head position error [%s]' % ('m' if vs != 1.0 else 'voxels'))
        mode = str(d['localization_mode']) if 'localization_mode' in d.files else 'offline (MATLAB noise model)'
        ax2.set_title('Localisation error, %s: final %.3f, max %.3f' % (mode, err[-1], err.max()))
        ax2.grid(True)
        f2.tight_layout()
        f2.savefig(os.path.splitext(path)[0] + '_loc_error.png', dpi=120)
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('npz', nargs='?', help='results file (default: newest in ~/vpass3d_results)')
    ap.add_argument('--video', default=None)
    a = ap.parse_args()
    path = a.npz
    if path is None:
        files = sorted(glob.glob(os.path.join(os.path.expanduser('~'), 'vpass3d_results', '*.npz')),
                       key=os.path.getmtime)
        if not files:
            raise SystemExit('No results file given and none in ~/vpass3d_results')
        path = files[-1]
    plot(path, a.video)


if __name__ == '__main__':
    main()

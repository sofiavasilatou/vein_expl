"""Summary print (same text as DEMO_VPASS_BIRRT_3D_video.m) and result files."""
import os
import time

import numpy as np

from vpass3d_planner.core.kinematics import fk_centers


def print_summary(result, verbose=True):
    sp = result['samplingPhase']
    print('Exploration status: %s\nStop reason: %s' % (result['status'], result['stopReason']))
    print('Bootstrap sampling: %d/%d steps (%s), fallback moves %d, dirs XYZ %s, final head %s' % (
        sp['executedSteps'], sp['requestedSteps'], sp['status'], sp['fallbackCount'],
        np.round(np.array(sp['directionsXYZ']), 3).tolist(), np.asarray(sp['finalHeadVoxel']).tolist()))
    if sp['blockedReason']:
        print('Sampling stopped: %s' % sp['blockedReason'])
    log = result['stepLog']
    print('Simulated motion steps: %d' % len(log))
    print('Observed volume: %.2f%% (%d/%d voxels); unknown voxels: %d' % (
        100 * result['coverageFraction'], result['observedVoxelCount'],
        result['totalVoxelCount'], result['unknownVoxelCount']))
    if log:
        print('Mean head displacement per replan: %.2f voxels' % np.mean(
            [s.get('headDisplacementCells', 0.0) for s in log]))
    print('Final head voxel [row col slice]: %s' % np.asarray(result['finalHeadVoxel']).tolist())
    if not verbose:
        return
    for s in log:
        if s.get('frontierVoxel') is not None:
            print('Replan %d: %d VPASS geo-states, tested %d robot configs, %d reachable; frontier %s, '
                  'head moved %.2f voxels, new geo measurements %d, position relative to start '
                  '[%.2f %.2f %.2f], localization residual %.3f (%s)' % (
                      s['step'], s['geoStateCount'], s['configurationsTested'],
                      s['feasibleRobotStateCount'], np.asarray(s['frontierVoxel']).tolist(),
                      s.get('headDisplacementCells', 0), s.get('newlyObservedVoxels', 0),
                      *s['relativePosition'], s['localizationResidual'], s['status']))
        if s['recoverySamplingSteps'] > 0 or s['recoverySamplingStatus'] != 'not_run':
            print('  Recovery sampler: %d steps, status %s, directions XYZ: %s' % (
                s['recoverySamplingSteps'], s['recoverySamplingStatus'],
                np.round(np.array(s['recoverySamplingDirectionsXYZ']), 3).tolist()))
        if s['usedKnownVeinFallback']:
            print('  Known-vein fallback used; estimated body exposure %.3f.' % s['knownVeinExposure'])
        if s['recoveryUsedKnownVeinFallback']:
            print('  Recovery sampler entered known vein because no known-safe 3-D step was available.')


def save_results(result, truth, out=None, map_file='', extra=None):
    cfg = result['cfg']
    if out is None:
        d = os.path.join(os.path.expanduser('~'), 'vpass3d_results')
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, time.strftime('vpass3d_%Y%m%d_%H%M%S.npz'))
    est = np.asarray(result['estimatedPathQ'])
    tru = np.asarray(result['pathQ'])
    stages = np.array([s['stageVoxel'] for s in result['stepLog'] if s.get('stageVoxel') is not None]
                      or np.zeros((0, 3)))
    fronts = np.array([s['frontierVoxel'] for s in result['stepLog']
                       if s.get('frontierVoxel') is not None] or np.zeros((0, 3)))
    data = dict(truth=truth, observed=result['observedMap'], estimatedPathQ=est, pathQ=tru,
                estHead=fk_centers(est, cfg)[:, -1, :] if len(est) else np.zeros((0, 3)),
                trueHead=fk_centers(tru, cfg)[:, -1, :] if len(tru) else np.zeros((0, 3)),
                stageVoxels=stages, frontierVoxels=fronts,
                startHeadVoxel=np.asarray(cfg['startHeadVoxel']),
                finalHeadVoxel=np.asarray(result['finalHeadVoxel']),
                veinThreshold=float(cfg['veinThreshold']), nModules=int(cfg['nModules']),
                linkLengthCells=float(cfg['linkLengthCells']), status=str(result['status']),
                stopReason=str(result['stopReason']), coverage=float(result['coverageFraction']),
                replanDistanceCells=float(cfg['replanDistanceCells']), map_file=str(map_file))
    if extra:
        data.update(extra)
    np.savez_compressed(out, **data)
    return out

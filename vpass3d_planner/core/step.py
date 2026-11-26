"""One receding-horizon planning move (port of vpass_birrt_3d_step.m)."""
import numpy as np

from .birrt import plan as birrt_plan
from .goals import goal_config_candidates
from .kinematics import fk_centers, xyz_to_voxel
from .objective import exploration_objective
from .vpass import select_frontier


def vpass_birrt_3d_step(observed, current_q, start_head_voxel, cfg, rng):
    """Returns a dict with the same fields as the MATLAB 'out' struct.

    rng: an RngHolder; like MATLAB, every Bi-RRT call reseeds it with
    randomSeed + testedGoals."""
    current_q = np.asarray(current_q, float)
    sz = observed.shape
    head = xyz_to_voxel(fk_centers(current_q, cfg)[-1], sz)
    vp = select_frontier(observed, head, start_head_voxel, cfg)
    out = dict(status=vp['status'], message=vp['message'], vpass=vp,
               pathQ=None, selectedStageVoxel=None, selectedFrontierVoxel=None,
               expectedNewVoxels=0, pathCost=np.inf, utility=-np.inf,
               veinClearance=np.nan, explorationRate=0.0, forwardProgress=0.0,
               goalQ=None, veinApproachReward=0.0, knownVeinExposure=0.0,
               testedGoals=0, rejectedGoalConfigs=0, robotStateSpace=[],
               startPoseFailures=0, goalPoseFailures=0, unknownGoalFailures=0,
               veinGoalFailures=0, boundaryGoalFailures=0,
               selfCollisionGoalFailures=0, rrtFailures=0,
               usedKnownVeinFallback=False, headVoxel=head)
    if vp['status'] != 'frontier_found':
        return out
    stages = vp['stageCandidates']
    n_stage = min(len(stages), int(cfg['maxStageCandidates']))
    best = None
    best_u, best_vn = -np.inf, -np.inf
    for allow in (False, True):
        for i_s in range(n_stage):
            stage = stages[i_s, :3].astype(int)
            vein_nb = stages[i_s, 5]
            goals = goal_config_candidates(stage, current_q, cfg, int(cfg['maxGoalConfigsPerStage']))
            for g in goals:
                rng.reseed(int(cfg['randomSeed']) + out['testedGoals'])
                out['testedGoals'] += 1
                plan = birrt_plan(observed, current_q, g, head, stage, cfg,
                                  allow_known_vein=allow, rng=rng.gen)
                if plan['status'] == 'endpoint_rejected':
                    msg = plan['message']
                    if 'collides' in msg or 'inside the vein' in msg:
                        out['rejectedGoalConfigs'] += 1
                        if 'Initial articulated' in msg or 'Start voxel' in msg:
                            out['startPoseFailures'] += 1
                        elif 'Goal articulated' in msg or 'Goal voxel' in msg:
                            out['goalPoseFailures'] += 1
                            out['unknownGoalFailures'] += 'unknown voxels' in msg
                            out['veinGoalFailures'] += 'vein voxels' in msg
                            out['boundaryGoalFailures'] += 'map boundary' in msg
                            out['selfCollisionGoalFailures'] += 'self-collision' in msg
                        continue
                    raise RuntimeError(msg)
                if plan['status'] != 'success':
                    out['rrtFailures'] += 1
                    continue
                obj = exploration_objective(observed, plan['pathQ'], cfg)
                frontier = vp['stageFrontiers'][i_s]
                out['robotStateSpace'].append(dict(
                    geoStateIndex=i_s + 1, stageVoxel=stage, frontierVoxel=frontier, q=g,
                    score=obj['score'], expectedNewVoxels=obj['expectedNewVoxels'],
                    pathCost=obj['pathCost'], usedKnownVein=allow,
                    knownVeinExposure=obj['knownVeinExposure']))
                if vein_nb > best_vn or (vein_nb == best_vn and obj['score'] > best_u):
                    best_vn, best_u = vein_nb, obj['score']
                    best = dict(plan=plan, stage=stage, frontier=frontier, obj=obj,
                                goalQ=g, usedKnownVein=allow)
        if best is not None:
            break
    if best is None:
        out['status'] = 'no_kinematic_route'
        out['message'] = (
            'VPASS found %d staging nodes; among %d tested poses, %d start poses and %d goal '
            'poses collided (unknown=%d, vein=%d, boundary=%d, self=%d); %d had no Bi-RRT '
            'connection.' % (len(stages), out['testedGoals'], out['startPoseFailures'],
                             out['goalPoseFailures'], out['unknownGoalFailures'],
                             out['veinGoalFailures'], out['boundaryGoalFailures'],
                             out['selfCollisionGoalFailures'], out['rrtFailures']))
        return out
    o = best['obj']
    out.update(status='success', usedKnownVeinFallback=best['usedKnownVein'],
               pathQ=best['plan']['pathQ'], selectedStageVoxel=best['stage'],
               selectedFrontierVoxel=best['frontier'], expectedNewVoxels=o['expectedNewVoxels'],
               pathCost=o['pathCost'], utility=o['score'], veinClearance=o['veinClearance'],
               explorationRate=o['explorationRate'], forwardProgress=o['forwardProgress'],
               veinApproachReward=o['veinApproachReward'],
               knownVeinExposure=o['knownVeinExposure'], goalQ=best['goalQ'])
    s = best['stage']
    if best['usedKnownVein']:
        out['message'] = ('No vein-avoiding route was found. Bi-RRT used the known-vein fallback '
                          'and found %d feasible robot states; selected stage [%d %d %d] with '
                          'expected sensor gain %d voxels.'
                          % (len(out['robotStateSpace']), s[0], s[1], s[2], o['expectedNewVoxels']))
    else:
        out['message'] = ('Bi-RRT found %d vein-avoiding robot states; selected stage [row col '
                          'slice] %d %d %d with expected sensor gain %d voxels.'
                          % (len(out['robotStateSpace']), s[0], s[1], s[2], o['expectedNewVoxels']))
    return out

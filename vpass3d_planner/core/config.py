"""Parameters. Names are identical to the MATLAB cfg fields so the two
code bases can be compared line by line.

DEFAULTS  = defaults of run_vpass_birrt_3d.m / vpass_birrt_3d_step.m /
            snake3d_exploration_objective.m / snake3d_birrt_plan.m (cfg.planner)
DEMO      = the values set in DEMO_VPASS_BIRRT_3D_video.m
"""
import copy
import math

import numpy as np

DEFAULTS = dict(
    mapVariable='MS3D', startHeadVoxel=[5, 25, 15], startQ=None, nModules=8,
    linkLengthCells=1.0, bodyRadiusCells=0.20, veinThreshold=20.0,
    maxJointAngle=math.pi / 2, dhTwist=math.pi / 2, sensorRadius=1,
    initialBodyObservationRadius=1, bodyObservationRadius=1, maxMotionSteps=100,
    replanDistanceCells=1.0, maxConfigsPerReplan=100, minHeadProgressCells=0.1,
    maxStalledReplans=25, targetCoverageFraction=1.0, samplingSteps=3,
    samplingDirectionXYZ=[1.0, 0.0, 0.0], samplingDirectionsXYZ=None,
    recoverySamplingSteps=8, samplingStepLengthCells=1.0,
    samplingCollisionResolution=0.20, maxStageCandidates=16, maxGoalConfigsPerStage=2,
    pathCostOffset=1.0, explorationWeight=1.0, clearanceWeight=0.05, clearanceScale=5.0,
    forwardObjectiveWeight=0.25, departureObjectiveWeight=0.25,
    targetVeinClearanceCells=0.8, approachClearanceScale=3.0, approachObjectiveWeight=10.0,
    veinFrontierReward=5.0, frontierGainReward=0.5, frontierExpansionReward=0.1,
    frontierDistanceWeight=1.0, knownVeinTraversalWeight=15.0,
    stopWhenVeinMapped=False, veinMappedPatience=3, veinStallReplans=100,  # extra stop rules (not in MATLAB)
    vpassAnchorVoxel=None, vpassLayerDimension=1, vpassLayerWeight=0.0,
    localizationPositionNoiseStd=0.0, localizationAngleNoiseStd=0.0,
    jointEncoderNoiseStd=0.0, geoSensorNoiseStd=0.0, randomSeed=1,
    # snake3d_birrt_plan defaults (MATLAB cfg.planner)
    maxRRTIterations=3000, rrtStep=1.0, edgeResolution=0.20, goalBias=0.12,
    outsideMapIsFree=False,
)

DEMO = dict(
    mapVariable='MS3D', startHeadVoxel=[10, 15, 30], nModules=12, linkLengthCells=1.0,
    bodyRadiusCells=0.20, veinThreshold=20.0, sensorRadius=1, vpassLayerDimension=1,
    vpassLayerWeight=0.0, maxMotionSteps=3000, maxStalledReplans=25,
    targetCoverageFraction=1.0, replanDistanceCells=1.0, samplingSteps=3,
    samplingDirectionsXYZ=[
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0],
        [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
        [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1],
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
        [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]],
    recoverySamplingSteps=8, maxStageCandidates=16, maxGoalConfigsPerStage=2,
    forwardObjectiveWeight=0.25, targetVeinClearanceCells=0.8, approachClearanceScale=3.0,
    approachObjectiveWeight=10.0, frontierGainReward=0.5, frontierExpansionReward=0.1,
    frontierDistanceWeight=1.0, localizationPositionNoiseStd=0.02,
    localizationAngleNoiseStd=0.01, jointEncoderNoiseStd=0.005, geoSensorNoiseStd=0.0,
    randomSeed=1,
)

_ALL26 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
          [1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0],
          [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1],
          [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
          [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
          [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]]


def make_config(overrides=None, demo=True):
    """Defaults <- DEMO values (if demo) <- overrides, then the same
    validation/normalisation as defaults() in run_vpass_birrt_3d.m."""
    cfg = copy.deepcopy(DEFAULTS)
    if demo:
        cfg.update(copy.deepcopy(DEMO))
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    cfg['startHeadVoxel'] = [int(v) for v in np.ravel(cfg['startHeadVoxel'])]
    if cfg.get('samplingDirectionsXYZ') is not None and len(cfg['samplingDirectionsXYZ']) > 0:
        dirs = np.asarray(cfg['samplingDirectionsXYZ'], float).reshape(-1, 3)
    else:
        dirs = np.vstack([np.asarray(cfg['samplingDirectionXYZ'], float).reshape(1, 3),
                          np.asarray(_ALL26, float)])
    norms = np.linalg.norm(dirs, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError('Every row of samplingDirectionsXYZ must be a nonzero [x y z] direction.')
    dirs = dirs / norms[:, None]
    uniq, seen = [], set()
    for d in dirs:                                  # unique(...,'rows','stable')
        key = tuple(np.round(d, 12))
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    cfg['samplingDirectionsXYZ'] = np.array(uniq)
    cfg['samplingDirectionXYZ'] = cfg['samplingDirectionsXYZ'][0].copy()
    cfg['stopWhenVeinMapped'] = bool(cfg['stopWhenVeinMapped'])
    if not 0 < float(cfg['targetCoverageFraction']) <= 1:
        raise ValueError('targetCoverageFraction must be in (0,1].')
    for k in ('nModules', 'maxMotionSteps', 'samplingSteps', 'recoverySamplingSteps',
              'maxStageCandidates', 'maxGoalConfigsPerStage', 'maxConfigsPerReplan',
              'maxStalledReplans', 'sensorRadius', 'maxRRTIterations', 'randomSeed',
              'vpassLayerDimension', 'veinMappedPatience', 'veinStallReplans'):
        cfg[k] = int(cfg[k])
    return cfg

"""Receding-horizon VPASS + snake Bi-RRT exploration (port of run_vpass_birrt_3d.m).

The MATLAB loop moves a simulated robot and reads the true map itself. Here
the loop is a generator that *asks* an executor to do those two things, so
the same decision logic runs offline (OfflineExecutor, = the MATLAB demo) and
in ROS 2 / Gazebo (explorer_node.py). The generator yields actions:

  ('init', q)            place the robot at q; reply: measured state (n,)
  ('move_abs', q)        execute planned state q; reply: measured state
  ('move_rel', dxyz)     translate the base by dxyz voxels; reply: measured state
  ('sense', r, which)    which = 'body' (all module centres) or 'head';
                         reply: readings (P, 2r+1, 2r+1, 2r+1), NaN = no reading,
                         sampled around the TRUE sensor voxels
  ('info', dict)         progress information; reply: None

"measured state" is the true configuration in simulation. Localisation
noise is then applied here (localizeFromInitial) and the readings are
registered at the ESTIMATED voxels (geoSense), exactly as in MATLAB.
"""
import numpy as np

from .collision import expected_sensor_gain, known_free_body_edge
from .kinematics import (fk_centers, quat_conj, quat_multiply, quat_to_rotm,
                         straight_initial_q, xyz_to_voxel)
from .step import vpass_birrt_3d_step
from .vpass import select_frontier


class RngHolder:
    """MATLAB has one global RNG which snake3d_birrt_plan reseeds on every
    call; the holder reproduces that behaviour."""

    def __init__(self, seed):
        self.reseed(seed)

    def reseed(self, seed):
        self.gen = np.random.default_rng(int(seed))


def localize_from_initial(q_true, q_init, cfg, rng):
    q_true = np.asarray(q_true, float)
    q_init = np.asarray(q_init, float)
    if np.linalg.norm(q_true - q_init) < 1e-12:
        return q_init.copy()
    g = rng.gen
    est = q_true.copy()
    q0 = q_init[3:7] / np.linalg.norm(q_init[3:7])
    qT = q_true[3:7] / np.linalg.norm(q_true[3:7])
    R0 = quat_to_rotm(q0)
    rel = R0.T @ (q_true[:3] - q_init[:3])
    rel = rel + float(cfg['localizationPositionNoiseStd']) * g.standard_normal(3)
    est[:3] = q_init[:3] + R0 @ rel
    q_rel = quat_multiply(quat_conj(q0), qT)
    if cfg['localizationAngleNoiseStd'] > 0:
        axis = g.standard_normal(3)
        axis = axis / max(np.linalg.norm(axis), np.finfo(float).eps)
        ang = float(cfg['localizationAngleNoiseStd']) * g.standard_normal()
        q_rel = quat_multiply(np.concatenate([[np.cos(ang / 2)], axis * np.sin(ang / 2)]), q_rel)
    qe = quat_multiply(q0, q_rel)
    est[3:7] = qe / np.linalg.norm(qe)
    if cfg['jointEncoderNoiseStd'] > 0:
        est[7:] = q_true[7:] + float(cfg['jointEncoderNoiseStd']) * g.standard_normal(len(q_true) - 7)
    return est


def read_blocks(truth, points_xyz, radius, noise_std=0.0, gen=None):
    """Sensor model: readings of truth in a (2r+1)^3 cube around every point.
    Used by the offline executor and by geo_sensor_node."""
    sz = np.array(truth.shape)
    r = max(0, int(radius))
    off = np.arange(-r, r + 1)
    pts = np.atleast_2d(points_xyz)
    out = np.full((len(pts), 2 * r + 1, 2 * r + 1, 2 * r + 1), np.nan)
    for k, p in enumerate(pts):
        v = xyz_to_voxel(p, sz) - 1
        ax = [v[i] + off for i in range(3)]
        ok = [(a >= 0) & (a < sz[i]) for i, a in enumerate(ax)]
        sub = truth[np.ix_(ax[0][ok[0]], ax[1][ok[1]], ax[2][ok[2]])].astype(float)
        if noise_std > 0:
            sub = sub + noise_std * gen.standard_normal(sub.shape)
        out[k][np.ix_(ok[0], ok[1], ok[2])] = sub
    return out


class Explorer:
    def __init__(self, map_shape, cfg):
        self.cfg = cfg
        self.sz = tuple(int(s) for s in map_shape)
        self.observed = np.full(self.sz, np.nan)
        self.rng = RngHolder(cfg['randomSeed'])
        self.currentQ = None
        self.trueQ = None
        self.last_move = None
        self.result = None
        self.stop_check = None        # optional callable(explorer) -> str or None (simulation only)
        self.vein_closed_count = 0
        self.vein_history = []         # measured-ore count per replan

    # ---------------------------------------------------------------- helpers
    def n_observed(self):
        return int(np.count_nonzero(np.isfinite(self.observed)))

    def head_voxel(self, q=None):
        q = self.currentQ if q is None else q
        return xyz_to_voxel(fk_centers(q, self.cfg)[-1], self.sz)

    def register(self, est_points, blocks, radius):
        """geoSense: write readings at the estimated voxels."""
        r = max(0, int(radius))
        off = np.arange(-r, r + 1)
        sz = np.array(self.sz)
        for p, blk in zip(np.atleast_2d(est_points), blocks):
            v = xyz_to_voxel(p, sz) - 1
            ax = [v[i] + off for i in range(3)]
            ok = [(a >= 0) & (a < sz[i]) for i, a in enumerate(ax)]
            sub = blk[np.ix_(ok[0], ok[1], ok[2])]
            dst = self.observed[np.ix_(ax[0][ok[0]], ax[1][ok[1]], ax[2][ok[2]])]
            fin = np.isfinite(sub)
            dst[fin] = sub[fin]
            self.observed[np.ix_(ax[0][ok[0]], ax[1][ok[1]], ax[2][ok[2]])] = dst

    def _sense(self, radius, which):
        blocks = yield ('sense', int(round(radius)), which)
        est = fk_centers(self.currentQ, self.cfg)
        pts = est if which == 'body' else est[-1:]
        self.register(pts, blocks, radius)

    def _localize(self, measured):
        self.trueQ = np.asarray(measured, float).copy()
        self.currentQ = localize_from_initial(self.trueQ, self.initialQ, self.cfg, self.rng)

    def _visit(self, headVisitCount):
        h = self.head_voxel() - 1
        headVisitCount[tuple(h)] += 1

    # ------------------------------------------------------------- main loop
    def run(self):
        cfg, sz = self.cfg, self.sz
        if cfg.get('startQ') is None:
            initialQ = straight_initial_q(cfg['startHeadVoxel'], cfg)
        else:
            initialQ = np.asarray(cfg['startQ'], float).ravel()
        self.initialQ = initialQ
        measured = yield ('init', initialQ)
        self._localize(measured)
        yield from self._sense(cfg['initialBodyObservationRadius'], 'body')
        yield from self._sense(cfg['sensorRadius'], 'head')
        head = self.head_voxel()
        startHeadVoxel = self.startHeadVoxel = head.copy()
        frontierAttemptCount = np.zeros(sz)
        frontierNoGainCount = np.zeros(sz)
        headVisitCount = self.headVisitCount = np.zeros(sz)
        headVisitCount[tuple(head - 1)] = 1
        forwardDirection = np.zeros(3)
        executedPathQ = [self.trueQ.copy()]
        estimatedPathQ = [self.currentQ.copy()]
        self.executedPathQ, self.estimatedPathQ = executedPathQ, estimatedPathQ
        sampling = dict(requestedSteps=cfg['samplingSteps'], executedSteps=0, status='disabled',
                        directionXYZ=cfg['samplingDirectionXYZ'], directionsXYZ=[],
                        fallbackCount=0, startHeadVoxel=head, finalHeadVoxel=head,
                        blockedReason='')
        self.sampling = sampling
        step_len = float(cfg['samplingStepLengthCells'])

        # ---- bootstrap sampling
        if cfg['samplingSteps'] > 0:
            sampling['status'] = 'complete'
            for _ in range(cfg['samplingSteps']):
                yield from self._sense(cfg['bodyObservationRadius'], 'body')
                yield from self._sense(cfg['sensorRadius'], 'head')
                selected = first = None
                blocked = 'sampling directions are blocked or provide no new sensed volume'
                for d in cfg['samplingDirectionsXYZ']:
                    cand = self.currentQ.copy()
                    cand[:3] += d * step_len
                    ok, reason, _ = known_free_body_edge(self.currentQ, cand, self.observed, cfg)
                    if not ok:
                        blocked = reason
                        continue
                    if first is None:
                        first = d
                    if expected_sensor_gain(cand, self.observed, cfg) > 0:
                        selected = d
                        break
                if selected is None and first is not None:
                    selected = first
                if selected is None:
                    sampling['status'] = 'stopped_blocked'
                    sampling['blockedReason'] = blocked
                    break
                measured = yield ('move_rel', selected * step_len)
                self._localize(measured)
                yield from self._sense(cfg['bodyObservationRadius'], 'body')
                yield from self._sense(cfg['sensorRadius'], 'head')
                executedPathQ.append(self.trueQ.copy())
                estimatedPathQ.append(self.currentQ.copy())
                sampling['executedSteps'] += 1
                sampling['directionsXYZ'].append(selected)
                if not np.array_equal(selected, cfg['samplingDirectionXYZ']):
                    sampling['fallbackCount'] += 1
                self._visit(headVisitCount)
        sampling['finalHeadVoxel'] = self.head_voxel()

        # ---- receding-horizon VPASS + Bi-RRT
        stepLog = self.stepLog = []
        status = 'step_limit'
        stalled = 0
        n_total = int(np.prod(sz))
        for step in range(1, cfg['maxMotionSteps'] + 1):
            plan_cfg = dict(cfg, forwardDirection=forwardDirection, initialQ=initialQ)
            observed_before = self.n_observed()
            move = vpass_birrt_3d_step(self.observed, self.currentQ, startHeadVoxel,
                                       plan_cfg, self.rng)
            self.last_move = move
            yield ('info', dict(step=step, move=move))
            head_before = fk_centers(self.currentQ, cfg)[-1]
            vp = move['vpass']
            entry = dict(step=step, headVoxel=self.head_voxel(), status=move['status'],
                         message=move['message'],
                         relativePosition=quat_to_rotm(initialQ[3:7]).T @ (self.currentQ[:3] - initialQ[:3]),
                         localizationResidual=float(np.linalg.norm(self.trueQ[:3] - self.currentQ[:3])),
                         vpassCandidateCount=len(vp['stageCandidates']),
                         geoStateCount=len(vp['stageCandidates']),
                         configurationsTested=move['testedGoals'],
                         feasibleRobotStateCount=len(move['robotStateSpace']),
                         usedKnownVeinFallback=move['usedKnownVeinFallback'],
                         knownVeinExposure=move['knownVeinExposure'],
                         stageVoxel=None, frontierVoxel=None, recoverySamplingSteps=0,
                         recoverySamplingStatus='not_run', recoverySamplingDirectionsXYZ=[],
                         recoveryVPASSStages=[], recoveryVPASSFrontiers=[],
                         recoveryUsedKnownVeinFallback=False)
            # ---- extra stop rules (not in the MATLAB code; off unless enabled)
            stop = self._extra_stop(vp)
            if stop:
                entry['message'] += ' ' + stop[1]
                stepLog.append(entry)
                status = stop[0]
                break
            if move['status'] != 'success':
                if vp.get('selectedFrontierVoxel') is not None:
                    f = np.asarray(vp['selectedFrontierVoxel'], int)
                    entry['frontierVoxel'] = f
                    frontierAttemptCount[tuple(f - 1)] += 1
                    frontierNoGainCount[tuple(f - 1)] += 1
                before = self.n_observed()
                rec = yield from self._recovery(headVisitCount, startHeadVoxel)
                entry.update(recoverySamplingSteps=rec['executedSteps'],
                             recoverySamplingDirectionsXYZ=rec['directionsXYZ'],
                             recoveryVPASSStages=rec['selectedStages'],
                             recoveryVPASSFrontiers=rec['selectedFrontiers'],
                             recoveryUsedKnownVeinFallback=rec['usedKnownVeinFallback'],
                             recoverySamplingStatus=rec['status'])
                entry['newlyObservedVoxels'] = self.n_observed() - before
                entry['executedConfigurations'] = rec['executedSteps']
                tip = fk_centers(self.currentQ, cfg)[-1]
                entry['finalHeadVoxel'] = self.head_voxel()
                entry['headDisplacementCells'] = float(np.linalg.norm(tip - head_before))
                if rec['executedSteps'] > 0:
                    d = np.array([tip[1] - head_before[1], tip[0] - head_before[0],
                                  tip[2] - head_before[2]])
                    if np.linalg.norm(d) > 1e-9:
                        forwardDirection = d / np.linalg.norm(d)
                    entry['message'] += ' Recovery sampling moved %d step(s) in 3-D (%s).' % (
                        rec['executedSteps'], rec['status'])
                    stepLog.append(entry)
                    continue
                entry['message'] += ' 3-D recovery sampling found no known-safe motion.'
                stepLog.append(entry)
                status = move['status']
                break

            entry.update(stageVoxel=move['selectedStageVoxel'],
                         frontierVoxel=move['selectedFrontierVoxel'],
                         expectedNewVoxels=move['expectedNewVoxels'], pathCost=move['pathCost'],
                         utility=move['utility'], veinClearance=move['veinClearance'],
                         forwardProgress=move['forwardProgress'])
            true_start = self.trueQ.copy()
            q_start = self.currentQ.copy()
            pathQ = move['pathQ']
            nxt, executed = 1, 0
            while nxt < len(pathQ) and executed < cfg['maxConfigsPerReplan']:
                next_q = pathQ[nxt]
                moved = np.linalg.norm(next_q - self.currentQ) > 1e-10
                measured = yield ('move_abs', next_q.copy())
                self._localize(measured)
                yield from self._sense(cfg['sensorRadius'], 'head')
                yield from self._sense(cfg['bodyObservationRadius'], 'body')
                executedPathQ.append(self.trueQ.copy())
                estimatedPathQ.append(self.currentQ.copy())
                executed += 1
                self._visit(headVisitCount)
                tip = fk_centers(self.currentQ, cfg)[-1]
                if np.linalg.norm(tip - head_before) >= cfg['replanDistanceCells']:
                    break
                nxt += 1
                if not moved and nxt >= len(pathQ):
                    break
            tip = fk_centers(self.currentQ, cfg)[-1]
            entry['finalHeadVoxel'] = self.head_voxel()
            entry['headDisplacementCells'] = float(np.linalg.norm(tip - head_before))
            entry['executedConfigurations'] = executed
            entry['newlyObservedVoxels'] = self.n_observed() - observed_before
            f = entry['frontierVoxel']
            if f is not None:
                i = tuple(np.asarray(f, int) - 1)
                frontierAttemptCount[i] += 1
                if entry['newlyObservedVoxels'] > 0:
                    frontierNoGainCount[i] = 0
                else:
                    frontierNoGainCount[i] += 1
            d = np.array([tip[1] - head_before[1], tip[0] - head_before[0], tip[2] - head_before[2]])
            if np.linalg.norm(d) > 1e-6:
                forwardDirection = d / np.linalg.norm(d)
            stepLog.append(entry)
            if entry['headDisplacementCells'] < cfg['minHeadProgressCells']:
                stalled = stalled + 1 if entry['newlyObservedVoxels'] == 0 else 0
            else:
                stalled = 0
            if self.n_observed() / n_total >= cfg['targetCoverageFraction']:
                status = 'coverage_target_reached'
                break
            if (executed == 0 or np.linalg.norm(self.currentQ - q_start) < 1e-10
                    or np.linalg.norm(self.trueQ - true_start) < 1e-10):
                status = 'no_motion'
                break
            if stalled >= cfg['maxStalledReplans']:
                status = 'no_head_progress'
                break

        self.result = self.snapshot(status)
        return self.result

    def _extra_stop(self, vp):
        """stopWhenVeinMapped: no reachable frontier touches measured ore for
        veinMappedPatience consecutive replans -> the outline of the ore found so
        far is closed. stop_check: external rule (e.g. % of true ore surface)."""
        cfg = self.cfg
        if cfg.get('stopWhenVeinMapped', False):
            with np.errstate(invalid='ignore'):
                n_vein = np.count_nonzero(np.isfinite(self.observed) & (self.observed < cfg['veinThreshold']))
            sc = vp['stageCandidates']
            vein_front = int(np.count_nonzero(sc[:, 5] > 0)) if len(sc) else 0
            self.vein_frontiers = vein_front
            if n_vein > 0 and vp['status'] == 'frontier_found' and vein_front == 0:
                self.vein_closed_count += 1
            else:
                self.vein_closed_count = 0
            if self.vein_closed_count >= int(cfg.get('veinMappedPatience', 3)):
                return ('vein_mapped', 'No reachable frontier touches the measured ore any more '
                        '(%d replans in a row): the ore outline is closed.' % self.vein_closed_count)
            n_stall = int(cfg.get('veinStallReplans', 0))
            self.vein_history.append(n_vein)
            if n_stall > 0 and n_vein > 0 and len(self.vein_history) > n_stall                     and self.vein_history[-1] <= self.vein_history[-1 - n_stall]:
                return ('vein_mapped_stalled', 'No new ore voxel measured in the last %d replans '
                        '(%d ore voxels measured): the reachable ore is mapped.' % (n_stall, n_vein))
        if self.stop_check is not None:
            why = self.stop_check(self)
            if why:
                return ('ore_surface_target', why)
        return None

    def snapshot(self, status='interrupted'):
        """Result dict (same fields as the MATLAB result struct); also usable
        while the run is still in progress."""
        cfg = self.cfg
        n_total = int(np.prod(self.sz))
        obs = self.n_observed()
        log = getattr(self, 'stepLog', [])
        return dict(
            status=status, stopReason=_status_message(status, log, cfg, obs, n_total),
            pathQ=np.array(getattr(self, 'executedPathQ', [])),
            estimatedPathQ=np.array(getattr(self, 'estimatedPathQ', [])),
            stepLog=log, finalQ=None if self.currentQ is None else self.currentQ.copy(),
            finalHeadVoxel=None if self.currentQ is None else self.head_voxel(),
            observedMap=self.observed, startHeadVoxel=getattr(self, 'startHeadVoxel', None),
            initialQ=getattr(self, 'initialQ', None),
            trueFinalQ=None if self.trueQ is None else self.trueQ.copy(),
            samplingPhase=getattr(self, 'sampling', dict(
                requestedSteps=cfg['samplingSteps'], executedSteps=0, status='not_run',
                directionsXYZ=[], fallbackCount=0, finalHeadVoxel=[0, 0, 0], blockedReason='')),
            cfg=cfg, observedVoxelCount=obs, totalVoxelCount=n_total,
            coverageFraction=obs / n_total, unknownVoxelCount=n_total - obs,
            headVisitCount=getattr(self, 'headVisitCount', None))

    # -------------------------------------------------------------- recovery
    def _recovery(self, headVisitCount, startHeadVoxel):
        """sample3DRecovery."""
        cfg = self.cfg
        step_len = float(cfg['samplingStepLengthCells'])
        info = dict(executedSteps=0, directionsXYZ=[], selectedStages=[], selectedFrontiers=[],
                    usedKnownVeinFallback=False, status='blocked')
        for _ in range(cfg['recoverySamplingSteps']):
            yield from self._sense(cfg['bodyObservationRadius'], 'body')
            yield from self._sense(cfg['sensorRadius'], 'head')
            safe = []
            used_fallback = False
            for allow in (False, True):
                for d in cfg['samplingDirectionsXYZ']:
                    cand = self.currentQ.copy()
                    cand[:3] += d * step_len
                    ok, _, exposure = known_free_body_edge(self.currentQ, cand, self.observed,
                                                           cfg, allow)
                    if not ok:
                        continue
                    safe.append(dict(q=cand, d=d, head=self.head_voxel(cand),
                                     gain=expected_sensor_gain(cand, self.observed, cfg),
                                     exp=exposure))
                if safe:
                    used_fallback = allow
                    break
            if not safe:
                info['status'] = ('no_known_safe_3d_step' if info['executedSteps'] == 0
                                  else 'stopped_no_known_safe_3d_step')
                return info
            cur_head = self.head_voxel()
            vp = select_frontier(self.observed, cur_head, startHeadVoxel, cfg)
            chosen = stage = frontier = None
            if vp['status'] == 'frontier_found':
                n_t = min(len(vp['stageCandidates']), cfg['maxStageCandidates'])
                for t in range(n_t):
                    t_stage = vp['stageCandidates'][t, :3].astype(int)
                    t_front = vp['stageFrontiers'][t]
                    target = t_front if np.array_equal(cur_head, t_stage) else t_stage
                    cur_d = np.linalg.norm(cur_head - target)
                    bp, be, bg, bm = 0.0, np.inf, -np.inf, None
                    for j, s in enumerate(safe):
                        prog = cur_d - np.linalg.norm(s['head'] - target)
                        if (prog > bp + 1e-9 or (abs(prog - bp) <= 1e-9 and (
                                s['exp'] < be - 1e-9 or (abs(s['exp'] - be) <= 1e-9
                                                        and s['gain'] > bg)))):
                            bp, be, bg, bm = prog, s['exp'], s['gain'], j
                    if bm is not None:
                        chosen, stage, frontier = safe[bm], t_stage, t_front
                        break
            if chosen is None:
                scores = [s['gain'] - cfg['knownVeinTraversalWeight'] * s['exp'] for s in safe]
                chosen = safe[int(np.argmax(scores))]
            measured = yield ('move_rel', chosen['d'] * step_len)
            self._localize(measured)
            yield from self._sense(cfg['bodyObservationRadius'], 'body')
            yield from self._sense(cfg['sensorRadius'], 'head')
            self.executedPathQ.append(self.trueQ.copy())
            self.estimatedPathQ.append(self.currentQ.copy())
            info['executedSteps'] += 1
            if used_fallback:
                info['usedKnownVeinFallback'] = True
            info['directionsXYZ'].append(chosen['d'])
            if stage is not None:
                info['selectedStages'].append(stage)
                info['selectedFrontiers'].append(frontier)
            self._visit(headVisitCount)
        info['status'] = 'complete_known_vein_fallback' if info['usedKnownVeinFallback'] else 'complete'
        return info


def _status_message(status, log, cfg, observed, total):
    if status == 'step_limit':
        return 'Reached maxMotionSteps (%d replanning cycles).' % cfg['maxMotionSteps']
    if status == 'no_head_progress':
        return ('Stopped after %d consecutive replans with less than %.2f-cell head movement and '
                'no newly observed voxels.' % (cfg['maxStalledReplans'], cfg['minHeadProgressCells']))
    if status == 'coverage_target_reached':
        return 'Reached the %.1f%% coverage target (observed %d of %d voxels).' % (
            100 * cfg['targetCoverageFraction'], observed, total)
    if status == 'vein_mapped':
        return ('Stopped because the measured ore outline is closed: no reachable unknown voxel '
                'touches measured ore (%d %s voxels observed).' % (observed, 'of %d' % total))
    if status == 'vein_mapped_stalled':
        return log[-1]['message'].split('. ')[-1] if log else status
    if status == 'ore_surface_target':
        return log[-1]['message'].split('voxels. ')[-1] if log else status
    if status == 'interrupted':
        return 'Run stopped by the user before the planner finished.'
    if status == 'no_motion':
        return 'Stopped because the last planned cycle produced no net robot motion.'
    if not log:
        return status
    return 'Planner stopped with status "%s": %s' % (status, log[-1]['message'])


class OfflineExecutor:
    """Simulated robot = what run_vpass_birrt_3d.m does internally."""

    def __init__(self, truth, cfg, rng):
        self.truth = np.asarray(truth, float)
        self.cfg = cfg
        self.rng = rng
        self.q = None

    def __call__(self, action):
        kind = action[0]
        if kind in ('init', 'move_abs'):
            self.q = np.asarray(action[1], float).copy()
            return self.q.copy()
        if kind == 'move_rel':
            self.q[:3] += np.asarray(action[1], float)
            return self.q.copy()
        if kind == 'sense':
            _, radius, which = action
            c = fk_centers(self.q, self.cfg)
            pts = c if which == 'body' else c[-1:]
            return read_blocks(self.truth, pts, radius, float(self.cfg['geoSensorNoiseStd']),
                               self.rng.gen)
        return None


def run_offline(truth, cfg, on_info=None):
    """Equivalent of result = run_vpass_birrt_3d(inputFile, cfg)."""
    ex = Explorer(truth.shape, cfg)
    exe = OfflineExecutor(truth, cfg, ex.rng)
    gen = ex.run()
    reply = None
    action = next(gen)
    while True:
        if action[0] == 'info' and on_info is not None:
            on_info(action[1], ex)
        reply = exe(action)
        try:
            action = gen.send(reply)
        except StopIteration as stop:
            return stop.value

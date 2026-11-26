#!/usr/bin/env python3
"""VPASS + snake Bi-RRT exploration in Gazebo with a point mass.

The decision logic is the port of the MATLAB code (core/explorer.py,
same generator as the offline run). This node is its executor:

* planner        runs in a worker thread (core.Explorer.run generator)
* motion         the point mass follows the snake HEAD of every planned
                 configuration; 3-D cascade controller (position -> velocity
                 -> force) publishes forces on the jx/jy/jz sliders (F = m a)
* sensing        asks geo_probe_node for magnetic-susceptibility readings at
                 the head and at the body modules (body shape from the
                 planner's snake model, placed at the robot's real position)
* localisation   localization_mode:
                   'ekf'    IMU + control-model EKF (ekf.py); the controller
                            and the map registration use the EKF estimate
                   'matlab' Gazebo ground truth + the MATLAB noise model
                            (localizeFromInitial, *NoiseStd parameters)
* RViz           /vpass3d/markers (measured ore/host, inferred interior, snake
                 body, planned head path, stage/frontier), /vpass3d/true_path,
                 /vpass3d/est_path
* results        ~/vpass3d_results/vpass3d_gz_<time>.npz (+ .png) at the end
                 or on Ctrl+C;  plot again with  ros2 run vpass3d_planner plot_results
"""
import math
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import ColorRGBA, Float64, Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from vpass3d_planner.core import Explorer, fk_centers, load_map, make_config
from vpass3d_planner.core.inference import inferred_interior, map_scores
from vpass3d_planner.core.mapio import cells_to_world, world_to_cells
from vpass3d_planner.ekf import PointMassEKF
from vpass3d_planner.paths import data_file
from vpass3d_planner.results import print_summary, save_results

FRAME = 'world'


class ExplorerNode(Node):
    def __init__(self):
        super().__init__('vpass3d_explorer', allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)
        P = self._p
        # ---------------- map / frames
        self.map_file = data_file(P('map_file', ''))
        self.truth = load_map(self.map_file, P('map_variable', 'MS3D'))   # size + final scores only
        self.vs = float(P('voxel_size', 0.5))
        self.origin = np.asarray(P('map_origin', [0.0, 0.0, 0.0]), float)
        self.mode = str(P('localization_mode', 'ekf')).lower()
        # ---------------- planner configuration (MATLAB cfg names)
        over = {}
        for name, prm in self.get_parameters_by_prefix('planner').items():
            over[name] = prm.value
        if 'samplingDirectionsXYZ' in over:
            over['samplingDirectionsXYZ'] = np.asarray(over['samplingDirectionsXYZ'], float).reshape(-1, 3)
        if self.mode == 'ekf':
            for k in ('localizationPositionNoiseStd', 'localizationAngleNoiseStd', 'jointEncoderNoiseStd'):
                over[k] = 0.0
        self.cfg = make_config(over)
        sv = self.cfg['startHeadVoxel']
        self.start = cells_to_world([sv[1], sv[0], sv[2]], self.vs, self.origin)
        # ---------------- control
        self.mass = float(P('mass', 1.0))
        self.damping = float(P('damping', 2.0))
        self.kp = float(P('kp_position', 1.5))
        self.kv = float(P('kv_velocity', 4.0))
        self.vmax = float(P('max_speed', 0.5))
        self.fmax = float(P('max_force', 4.0))
        self.tol = float(P('arrive_tolerance', 0.04))
        self.move_timeout = float(P('move_timeout', 30.0))
        self.zupt_after = float(P('zupt_after', 1.0))
        self.results_dir = os.path.expanduser(P('results_dir', '~/vpass3d_results'))
        self.show_plot = bool(P('show_plot', True))
        # ---------------- state
        self.true_p = None
        self.true_v = np.zeros(3)
        self.ekf = PointMassEKF(self.start, float(P('ekf.acc_noise', 0.05)),
                                float(P('ekf.bias_walk', 0.002)), float(P('ekf.zupt_std', 0.01)),
                                float(P('ekf.control_std', 0.15)), self.mass, self.damping)
        self.last_imu_t = None
        self.force = np.zeros(3)
        # extra localisation sensors (ekf mode)
        self.sim_rng = np.random.default_rng(int(self.cfg['randomSeed']) + 7)
        self.odom_on = bool(P('odometry.enabled', False))
        self.odom_rate = float(P('odometry.rate', 20.0))
        self.odom_slip = float(P('odometry.slip', 0.02))
        self.odom_noise = float(P('odometry.noise_std', 0.01))
        self.odom_scale = 1.0 - abs(self.odom_slip)       # pads slip -> robot moves less than measured
        self.odom_last = 0.0
        self.beacon_on = bool(P('beacons.enabled', False))
        self.beacon_period = float(P('beacons.period', 60.0))
        self.beacon_std = float(P('beacons.std', 0.15))
        self.beacon_last = time.time()
        self.n_beacon_fixes = 0
        self.target = self.start.copy()
        self.moving = False
        self.zero_force_since = None
        self.action = None
        self.action_t0 = 0.0
        self.exec_q = None
        self.sense_id = 0
        self.sense_sent = 0.0
        self.sense_msg = None
        self.true_heads, self.est_heads_live, self.loc_err = [], [], []
        self.done = False
        self.result = None
        self.t_start = time.time()
        self.last_info = None
        self.inferred = None
        # ---------------- ROS I/O
        self.pub_f = [self.create_publisher(Float64, '/model/probe/joint/%s/cmd_force' % j, 10)
                      for j in ('jx', 'jy', 'jz')]
        self.pub_req = self.create_publisher(Float64MultiArray, '/vpass3d/sense_request', 10)
        self.pub_mk = self.create_publisher(MarkerArray, '/vpass3d/markers', 2)
        self.pub_tp = self.create_publisher(Path, '/vpass3d/true_path', 2)
        self.pub_ep = self.create_publisher(Path, '/vpass3d/est_path', 2)
        self.pub_pose = self.create_publisher(PoseStamped, '/vpass3d/estimated_pose', 10)
        self.create_subscription(JointState, P('joint_state_topic',
                                 '/world/vpass3d/model/probe/joint_state'), self.on_js, 20)
        self.create_subscription(Imu, P('imu_topic', '/probe/imu'), self.on_imu, 50)
        self.create_subscription(Float64MultiArray, '/vpass3d/sense_reply', self.on_reply, 10)
        self.path_true, self.path_est = Path(), Path()
        self.path_true.header.frame_id = self.path_est.header.frame_id = FRAME
        # ---------------- planner
        self.explorer = Explorer(self.truth.shape, self.cfg)
        # simulation stop rules (use the true map / wall time; not part of the MATLAB algorithm)
        self.surface_target = float(P('stop_at_ore_surface_fraction', 0.0))
        self.stall_minutes = float(P('stall_minutes', 0.0))
        self.max_run_minutes = float(P('max_run_minutes', 0.0))
        from scipy import ndimage
        t_ore = self.truth < self.cfg['veinThreshold']
        self.true_surface = t_ore & ~ndimage.binary_erosion(
            t_ore, structure=ndimage.generate_binary_structure(3, 1), border_value=1)
        self.best_surface = -1
        self.best_surface_t = time.time()
        self.explorer.stop_check = self.surface_stop
        self.gen = self.explorer.run()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.started = False
        self.create_timer(1.0 / float(P('control_rate', 50.0)), self.on_control)
        self.create_timer(1.0 / float(P('marker_rate', 1.0)), self.publish_markers)
        self.get_logger().info(
            'VPASS 3-D explorer: map %s %s, voxel %.2f m, start head voxel %s = %s m, '
            'localisation %s, snake %d modules' % (
                os.path.basename(self.map_file), self.truth.shape, self.vs, sv,
                np.round(self.start, 2).tolist(), self.mode, self.cfg['nModules']))
        if self.mode == 'ekf':
            self.get_logger().info(
                'EKF sensors: IMU + control model + zero-velocity updates'
                + (' + odometry (%.0f Hz, slip %.0f%%, noise %.3f m/s)' % (
                    self.odom_rate, 100 * self.odom_slip, self.odom_noise) if self.odom_on else '')
                + (' + beacons (every %.0f s, %.2f m)' % (self.beacon_period, self.beacon_std)
                   if self.beacon_on else ''))

    # ------------------------------------------------------------ helpers
    def surface_stop(self, ex):
        """Simulation-only stop rules, checked once per replan:
        * stop_at_ore_surface_fraction: enough of the TRUE ore surface measured
        * stall_minutes: the measured ore surface has not grown for this long
        * max_run_minutes: total time limit"""
        with np.errstate(invalid='ignore'):
            vein = np.isfinite(ex.observed) & (ex.observed < self.cfg['veinThreshold'])
        n = int(np.count_nonzero(vein & self.true_surface))
        frac = n / max(int(self.true_surface.sum()), 1)
        now = time.time()
        if n > self.best_surface:
            self.best_surface, self.best_surface_t = n, now
        if self.surface_target > 0 and frac >= self.surface_target:
            return 'Measured %.1f%% of the true ore surface (target %.1f%%).' % (
                100 * frac, 100 * self.surface_target)
        if self.stall_minutes > 0 and now - self.best_surface_t > 60 * self.stall_minutes:
            return ('No new ore surface measured for %.0f min; stopping at %.1f%% of the true ore '
                    'surface (target %.0f%% not reachable).' % (self.stall_minutes, 100 * frac,
                                                               100 * self.surface_target))
        if self.max_run_minutes > 0 and now - self.t_start > 60 * self.max_run_minutes:
            return 'Time limit of %.0f min reached at %.1f%% of the true ore surface.' % (
                self.max_run_minutes, 100 * frac)
        return None

    def _p(self, name, default):
        return self.get_parameter(name).value if self.has_parameter(name) else default

    def w(self, xyz_cells):
        return cells_to_world(xyz_cells, self.vs, self.origin)

    def c(self, p_world):
        return world_to_cells(p_world, self.vs, self.origin)

    def feedback(self):
        if self.mode == 'ekf':
            return self.ekf.p, self.ekf.v
        return self.true_p.copy(), self.true_v.copy()

    # ------------------------------------------------------------ callbacks
    def on_js(self, msg):
        pos = dict(zip(msg.name, msg.position))
        vel = dict(zip(msg.name, msg.velocity)) if len(msg.velocity) else {}
        if all(j in pos for j in ('jx', 'jy', 'jz')):
            self.true_p = self.start + np.array([pos['jx'], pos['jy'], pos['jz']])
            if vel:
                self.true_v = np.array([vel.get('jx', 0.0), vel.get('jy', 0.0), vel.get('jz', 0.0)])

    def on_imu(self, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        if self.last_imu_t is not None:
            self.ekf.predict(a, t - self.last_imu_t)
            self.ekf.update_control(a, self.force)
        self.last_imu_t = t

    def on_reply(self, msg):
        if self.action is None or self.action[0] != 'sense':
            return
        d = np.asarray(msg.data, float)
        if int(d[0]) != self.sense_id:
            return
        n, r = int(d[1]), int(d[2])
        w = 2 * r + 1
        blocks = d[3:].reshape(n, w, w, w)
        self.reply(blocks)

    # ------------------------------------------------------------ planner I/O
    def reply(self, value):
        self.action = None
        self.future = self.pool.submit(self.gen.send, value)

    def start_action(self, action):
        kind = action[0]
        self.action = action
        self.action_t0 = time.time()
        if kind == 'init':
            self.exec_q = np.asarray(action[1], float).copy()
            self.log_pose()
            self.reply(self.exec_q.copy())
        elif kind in ('move_abs', 'move_rel'):
            if kind == 'move_abs':
                self.exec_q = np.asarray(action[1], float).copy()
            else:
                self.exec_q[:3] += np.asarray(action[1], float)
            self.target = self.w(fk_centers(self.exec_q, self.cfg)[-1])
            self.moving = True
        elif kind == 'sense':
            _, radius, which = action
            body = fk_centers(self.exec_q, self.cfg)
            pts = body if which == 'body' else body[-1:]
            offs = (pts - body[-1]) * self.vs
            self.sense_id += 1
            m = Float64MultiArray()
            m.data = [float(self.sense_id), float(radius), float(len(offs))] + offs.ravel().tolist()
            self.sense_msg = m
            self.pub_req.publish(m)
            self.sense_sent = time.time()
        elif kind == 'info':
            self.last_info = action[1]
            mv = action[1]['move']
            if action[1]['step'] % 10 == 1 or mv['status'] != 'success':
                self.get_logger().info('[replan %d] %s | coverage %.2f%% | head voxel %s | '
                                       'frontiers touching ore: %s | %s' % (
                    action[1]['step'], mv['status'], 100 * self.explorer.n_observed() / self.truth.size,
                    self.explorer.head_voxel().tolist(),
                    int(np.count_nonzero(mv['vpass']['stageCandidates'][:, 5] > 0))
                    if len(mv['vpass']['stageCandidates']) else 0, mv['message'][:120]))
            self.reply(None)

    def finish_move(self):
        p, _ = self.feedback()
        measured = self.exec_q.copy()
        measured[:3] += self.c(p) - fk_centers(self.exec_q, self.cfg)[-1]
        self.exec_q = measured
        self.moving = False
        self.log_pose()
        self.reply(measured.copy())

    def log_pose(self):
        tp = self.true_p if self.true_p is not None else self.start
        ep = self.ekf.p if self.mode == 'ekf' else None
        self.true_heads.append(self.c(tp))
        stamp = self.get_clock().now().to_msg()
        for path, p in ((self.path_true, tp), (self.path_est, ep if ep is not None else tp)):
            ps = PoseStamped()
            ps.header.frame_id = FRAME
            ps.header.stamp = stamp
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, p)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        if ep is not None:
            self.loc_err.append(float(np.linalg.norm(ep - tp)))

    # ------------------------------------------------------------ control loop
    def on_control(self):
        if self.done:
            return
        if self.true_p is None:
            self.get_logger().info('Waiting for Gazebo joint states (is the bridge running?)',
                                   throttle_duration_sec=3.0)
            return
        if not self.started:
            self.started = True
            self.future = self.pool.submit(next, self.gen)
        # planner step finished?
        if self.future is not None and self.future.done():
            fut, self.future = self.future, None
            try:
                act = fut.result()
                self.start_action(act)
            except StopIteration as stop:
                self.result = stop.value
                self.done = True
                self.publish_force(np.zeros(3))
                return
            except Exception:
                self.get_logger().error('Planner error:\n' + traceback.format_exc())
                self.result = self.explorer.snapshot('planner_error')
                self.done = True
                self.publish_force(np.zeros(3))
                return
        p, v = self.feedback()
        if self.moving:
            e = self.target - p
            if np.linalg.norm(e) < self.tol:
                self.finish_move()
            elif time.time() - self.action_t0 > self.move_timeout:
                self.get_logger().warn('Move timeout (%.0f s), error %.3f m; continuing from here'
                                       % (self.move_timeout, np.linalg.norm(e)))
                self.finish_move()
        if self.moving:
            e = self.target - p
            v_des = self.kp * e
            sp = np.linalg.norm(v_des)
            if sp > self.vmax:
                v_des *= self.vmax / sp
            f = self.mass * self.kv * (v_des - v) + self.damping * v
            fn = np.linalg.norm(f)
            if fn > self.fmax:
                f *= self.fmax / fn
            self.zero_force_since = None
        else:
            f = np.zeros(3)                       # stop and measure / plan
            if self.zero_force_since is None:
                self.zero_force_since = time.time()
            elif self.mode == 'ekf' and time.time() - self.zero_force_since > self.zupt_after:
                self.ekf.update_zupt()
        if self.mode == 'ekf':
            self.localisation_sensors()
        self.publish_force(f)
        if self.action is not None and self.action[0] == 'sense' and time.time() - self.sense_sent > 1.0:
            self.pub_req.publish(self.sense_msg)    # probe not answering yet: resend
            self.sense_sent = time.time()
            self.get_logger().warn('Waiting for geo_probe_node reply...', throttle_duration_sec=5.0)
        ps = PoseStamped()
        ps.header.frame_id = FRAME
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, p)
        ps.pose.orientation.w = 1.0
        self.pub_pose.publish(ps)

    def localisation_sensors(self):
        """Emulated extra sensors for the EKF (ground truth + realistic errors)."""
        now = time.time()
        if self.odom_on and now - self.odom_last >= 1.0 / self.odom_rate:
            self.odom_last = now
            # actuator odometry: the measured speed is the speed the pushers produced; the
            # robot really moved (1 - slip) of it, so the measurement over-reads by 1/(1-slip)
            v_meas = self.true_v / self.odom_scale + self.odom_noise * self.sim_rng.standard_normal(3)
            self.ekf.update_velocity(v_meas, self.odom_noise + 1e-3)
        if self.beacon_on and now - self.beacon_last >= self.beacon_period:
            self.beacon_last = now
            p_meas = self.true_p + self.beacon_std * self.sim_rng.standard_normal(3)
            self.ekf.update_position(p_meas, self.beacon_std)
            self.n_beacon_fixes += 1

    def publish_force(self, f):
        self.force = np.asarray(f, float)
        for pub, val in zip(self.pub_f, self.force):
            m = Float64()
            m.data = float(val)
            pub.publish(m)

    # ------------------------------------------------------------ RViz
    def _marker(self, mid, mtype, scale, rgba, ns='vpass3d'):
        m = Marker()
        m.header.frame_id = FRAME
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = float(scale)
        m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
        return m

    def _pts(self, xyz_world):
        return [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in xyz_world]

    def _voxels_world(self, mask):
        idx = np.argwhere(mask)                       # row, col, slice (0-based)
        return self.origin + idx[:, [1, 0, 2]] * self.vs

    def publish_markers(self):
        ex = self.explorer
        if ex.currentQ is None:
            return
        thr = self.cfg['veinThreshold']
        obs = ex.observed.copy()
        fin = np.isfinite(obs)
        with np.errstate(invalid='ignore'):
            ore = fin & (obs < thr)
            host = fin & (obs >= thr)
        ma = MarkerArray()
        m = self._marker(0, Marker.CUBE_LIST, self.vs * 0.95, (0.85, 0.2, 0.15, 0.9))
        m.points = self._pts(self._voxels_world(ore))
        ma.markers.append(m)
        m = self._marker(1, Marker.CUBE_LIST, self.vs * 0.9, (0.6, 0.6, 0.6, 0.06))
        m.points = self._pts(self._voxels_world(host))
        ma.markers.append(m)
        if int(time.time()) % 5 == 0 or self.inferred is None:
            self.inferred = inferred_interior(obs, thr)
        m = self._marker(2, Marker.CUBE_LIST, self.vs * 0.6, (1.0, 0.6, 0.1, 0.6))
        m.points = self._pts(self._voxels_world(self.inferred))
        ma.markers.append(m)
        body = self.w(fk_centers(ex.currentQ, self.cfg))
        m = self._marker(3, Marker.LINE_STRIP, 0.08, (0.1, 0.4, 1.0, 1.0))
        m.points = self._pts(body)
        ma.markers.append(m)
        m = self._marker(4, Marker.SPHERE_LIST, 0.18, (0.2, 0.6, 1.0, 1.0))
        m.points = self._pts(body)
        ma.markers.append(m)
        mv = ex.last_move
        if mv is not None and mv.get('pathQ') is not None:
            m = self._marker(5, Marker.LINE_STRIP, 0.05, (0.1, 0.9, 0.3, 1.0))
            m.points = self._pts(self.w(fk_centers(mv['pathQ'], self.cfg)[:, -1, :]))
            ma.markers.append(m)
            for mid, key, col in ((6, 'selectedStageVoxel', (0.1, 0.7, 0.2, 1.0)),
                                  (7, 'selectedFrontierVoxel', (1.0, 0.45, 0.0, 1.0))):
                vxl = mv.get(key)
                if vxl is not None:
                    m = self._marker(mid, Marker.SPHERE, 0.3, col)
                    p = self.w([vxl[1], vxl[0], vxl[2]])
                    m.pose.position = Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                    ma.markers.append(m)
        self.pub_mk.publish(ma)
        stamp = self.get_clock().now().to_msg()
        self.path_true.header.stamp = self.path_est.header.stamp = stamp
        self.pub_tp.publish(self.path_true)
        if self.mode == 'ekf':
            self.pub_ep.publish(self.path_est)
        if not hasattr(self, 'true_surface'):
            from scipy import ndimage
            t_ore = self.truth < thr
            self.true_surface = t_ore & ~ndimage.binary_erosion(
                t_ore, structure=ndimage.generate_binary_structure(3, 1), border_value=1)
        surf = 100.0 * np.count_nonzero(ore & self.true_surface) / max(int(self.true_surface.sum()), 1)
        err = self.loc_err[-1] if self.loc_err else float('nan')
        self.get_logger().info('ore surface measured %.1f%%%s | coverage %.2f%% | ore voxels %d | '
                               'localisation error %.3f m | running %.1f min' % (
                                   surf, ' (stop at %.0f%%)' % (100 * self.surface_target)
                                   if self.surface_target > 0 else '',
                                   100 * ex.n_observed() / self.truth.size, int(ore.sum()), err,
                                   (time.time() - self.t_start) / 60), throttle_duration_sec=30.0)

    # ------------------------------------------------------------ results
    def save(self, status=None):
        res = self.result if self.result is not None else self.explorer.snapshot(status or 'interrupted')
        th = np.array(self.true_heads) if self.true_heads else np.zeros((0, 3))
        extra = dict(trueHeadGazebo=th, localization_mode=self.mode, voxel_size=self.vs,
                     map_origin=self.origin, gazebo=True,
                     locError=np.array(self.loc_err), elapsed_min=(time.time() - self.t_start) / 60,
                     odometry=self.odom_on, beacons=self.beacon_on, beacon_fixes=self.n_beacon_fixes)
        out = os.path.join(self.results_dir, time.strftime('vpass3d_gz_%Y%m%d_%H%M%S.npz'))
        os.makedirs(self.results_dir, exist_ok=True)
        path = save_results(res, self.truth, out, map_file=self.map_file, extra=extra)
        print_summary(res, verbose=False)
        inf = inferred_interior(res['observedMap'], self.cfg['veinThreshold'])
        s = map_scores(res['observedMap'], self.truth, self.cfg['veinThreshold'], inf)
        print('Ore surface measured: %d / %d voxels; inferred interior %d voxels (%.0f%% correct); '
              'measured-map accuracy %.3f' % (s['ore_surface_measured'], s['ore_surface_total'],
                                              s['inferred_voxels'], 100 * (s['inferred_correct'] or 0),
                                              s['measured_accuracy']))
        if self.loc_err:
            print('Localisation error (true vs estimate) final %.3f m, max %.3f m' % (
                self.loc_err[-1], max(self.loc_err)))
        print('Results saved to %s' % path)
        return path


def main():
    rclpy.init()
    node = ExplorerNode()
    status = None
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        status = 'interrupted'
        print('\nCtrl+C: saving results of the run so far...')
    try:
        node.publish_force(np.zeros(3))
    except Exception:
        pass
    path = node.save(status)
    node.pool.shutdown(wait=False, cancel_futures=True)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    if node.show_plot:
        from vpass3d_planner.plot_results import plot
        plot(path)


if __name__ == '__main__':
    main()
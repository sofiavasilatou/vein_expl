#!/usr/bin/env python3
"""Magnetic-susceptibility probe emulator (Gazebo has no such sensor).

Takes the TRUE position of the point mass from Gazebo (joint states of the
three sliders + spawn position) and reads the 3-D ore map around the sensor
points, exactly like geoSense in run_vpass_birrt_3d.m reads the true map.

request  /vpass3d/sense_request  Float64MultiArray
         [id, radius, n, dx1, dy1, dz1, ..., dxn, dyn, dzn]
         offsets (m, world frame) of the sensors from the head (the body
         shape comes from the planner's snake model)
reply    /vpass3d/sense_reply    Float64MultiArray
         [id, n, radius, values (n * (2r+1)^3, NaN = outside the map)]
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from vpass3d_planner.core.explorer import read_blocks
from vpass3d_planner.core.mapio import cells_to_world, load_map, world_to_cells
from vpass3d_planner.paths import data_file


class GeoProbe(Node):
    def __init__(self):
        super().__init__('vpass3d_geo_probe', allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)
        self.map_file = data_file(self._p('map_file', ''))
        self.truth = load_map(self.map_file, self._p('map_variable', 'MS3D'))
        self.vs = float(self._p('voxel_size', 0.5))
        self.origin = np.asarray(self._p('map_origin', [0.0, 0.0, 0.0]), float)
        sv = [int(v) for v in self._p('planner.startHeadVoxel', [8, 21, 15])]
        self.start = cells_to_world([sv[1], sv[0], sv[2]], self.vs, self.origin)
        self.noise = float(self._p('planner.geoSensorNoiseStd', 0.0))
        self.rng = np.random.default_rng(int(self._p('planner.randomSeed', 1)) + 1000)
        self.q = None
        self.create_subscription(JointState, self._p('joint_state_topic',
                                 '/world/vpass3d/model/probe/joint_state'), self.on_js, 10)
        self.create_subscription(Float64MultiArray, '/vpass3d/sense_request', self.on_req, 10)
        self.pub = self.create_publisher(Float64MultiArray, '/vpass3d/sense_reply', 10)
        self.get_logger().info('Probe ready: map %s %s, voxel %.2f m, start %s m' % (
            self.map_file, self.truth.shape, self.vs, np.round(self.start, 3).tolist()))

    def _p(self, name, default):
        return self.get_parameter(name).value if self.has_parameter(name) else default

    def on_js(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in ('jx', 'jy', 'jz')):
            self.q = np.array([pos['jx'], pos['jy'], pos['jz']])

    def on_req(self, msg):
        if self.q is None:
            self.get_logger().warn('No joint state from Gazebo yet; request ignored',
                                   throttle_duration_sec=2.0)
            return
        d = np.asarray(msg.data, float)
        rid, radius, n = d[0], int(d[1]), int(d[2])
        offs = d[3:3 + 3 * n].reshape(n, 3)
        head = self.start + self.q
        pts_cells = world_to_cells(head + offs, self.vs, self.origin)
        blocks = read_blocks(self.truth, pts_cells, radius, self.noise, self.rng)
        out = Float64MultiArray()
        out.data = [float(rid), float(n), float(radius)] + blocks.ravel().tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    node = GeoProbe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

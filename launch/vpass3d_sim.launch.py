"""Gazebo point-mass simulation of the 3-D VPASS + snake Bi-RRT explorer.

    ros2 launch vpass3d_planner vpass3d_sim.launch.py            # Gazebo + bridge + probe + RViz
    ros2 run vpass3d_planner explorer_node --ros-args --params-file <share>/config/params.yaml
                                                                 # planner, in a second terminal
Options:
    params:=/path/params.yaml   rviz:=false   gui:=false   explorer:=true (start it here too)
    localization_mode:=matlab   (overrides the yaml; use the same for explorer_node)
The world (ore mesh from the map, probe at planner.startHeadVoxel) is rebuilt
into ~/.ros/vpass3d on every launch from the same params file.
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    share = get_package_share_directory('vpass3d_planner')
    params = LaunchConfiguration('params').perform(context)
    with open(params) as f:
        p = yaml.safe_load(f)['/**']['ros__parameters']
    from vpass3d_planner.make_world import build
    from vpass3d_planner.paths import data_file
    sdf, _ = build(data_file(p.get('map_file', '')), p.get('map_variable', 'MS3D'),
                   float(p.get('voxel_size', 0.5)), p.get('map_origin', [0.0, 0.0, 0.0]),
                   p['planner']['startHeadVoxel'], '~/.ros/vpass3d',
                   threshold=float(p['planner'].get('veinThreshold', 20.0)),
                   mass=float(p.get('mass', 1.0)), acc_std=float(p.get('imu_acc_std', 0.02)),
                   acc_bias=float(p.get('imu_acc_bias', 0.01)), damping=float(p.get('damping', 2.0)))
    gz = ['ign', 'gazebo', '-r', sdf]
    if LaunchConfiguration('gui').perform(context).lower() in ('false', '0'):
        gz.insert(3, '-s')
    over = {}
    mode = LaunchConfiguration('localization_mode').perform(context)
    if mode:
        over['localization_mode'] = mode
    actions = [
        ExecuteProcess(cmd=gz, output='screen'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='vpass3d_bridge',
             parameters=[{'config_file': os.path.join(share, 'config', 'bridge.yaml')}],
             output='screen'),
        Node(package='vpass3d_planner', executable='geo_probe_node', parameters=[params],
             output='screen'),
        # gives RViz the 'world' frame
        Node(package='tf2_ros', executable='static_transform_publisher', name='vpass3d_world_tf',
             arguments=['--frame-id', 'world', '--child-frame-id', 'vpass3d_map'], output='log'),
    ]
    if LaunchConfiguration('rviz').perform(context).lower() not in ('false', '0'):
        actions.append(Node(package='rviz2', executable='rviz2', output='log',
                            arguments=['-d', os.path.join(share, 'config', 'vpass3d.rviz')]))
    if LaunchConfiguration('explorer').perform(context).lower() in ('true', '1'):
        actions.append(TimerAction(period=6.0, actions=[
            Node(package='vpass3d_planner', executable='explorer_node', output='screen',
                 emulate_tty=True, parameters=[params, over])]))
    return actions


def generate_launch_description():
    share = get_package_share_directory('vpass3d_planner')
    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=os.path.join(share, 'config', 'params.yaml')),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('explorer', default_value='false'),
        DeclareLaunchArgument('localization_mode', default_value=''),
        OpaqueFunction(function=_setup),
    ])

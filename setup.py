from glob import glob

from setuptools import find_packages, setup

package_name = 'vpass3d_planner'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/data', glob('data/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='3-D VPASS + snake Bi-RRT exploration (port of the MATLAB code) with Gazebo point mass',
    license='TODO',
    entry_points={
        'console_scripts': [
            'explorer_node = vpass3d_planner.explorer_node:main',
            'geo_probe_node = vpass3d_planner.geo_probe_node:main',
            'run_offline = vpass3d_planner.run_offline:main',
            'plot_results = vpass3d_planner.plot_results:main',
            'make_world = vpass3d_planner.make_world:main',
            'convert_minotaur = vpass3d_planner.convert_minotaur:main',
        ],
    },
)

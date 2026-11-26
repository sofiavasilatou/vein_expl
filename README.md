# vpass3d_planner

3-D VPASS + snake Bi-RRT ore exploration: a Python / ROS 2 port of the MATLAB code
(`DEMO_VPASS_BIRRT_3D_video.m` and the functions it calls), and a Gazebo (Ignition
Fortress) simulation in which a **point mass** executes the plans.

Tested target: Ubuntu 22.04, ROS 2 Humble, Ignition Gazebo Fortress, `ros_gz_bridge`.

## 1. What is where

| MATLAB file | Python (`vpass3d_planner/core/`) |
|---|---|
| `DEMO_VPASS_BIRRT_3D_video.m` | `run_offline.py` (+ `plot_results.py` for the figure/video), values in `config.py: DEMO` |
| `run_vpass_birrt_3d.m` | `explorer.py` (`Explorer.run`, `localize_from_initial`, `read_blocks`/`register` = geoSense, `_recovery` = sample3DRecovery) |
| `vpass_birrt_3d_step.m` | `step.py` |
| `vpass3d_select_frontier.m` | `vpass.py` |
| `snake3d_birrt_plan.m` | `birrt.py` (poseFree / footprintFree / knownFreeBodyEdge in `collision.py`) |
| `snake3d_goal_config_candidates.m` | `goals.py` |
| `snake3d_exploration_objective.m` | `objective.py` |
| `snake3d_forward_kinematics.m` | `kinematics.py` |

* Parameter names are the **same as the MATLAB `cfg` fields** (`nModules`, `sensorRadius`,
  `veinFrontierReward`, ...). Conventions are unchanged: voxels `[row col slice]` (1-based),
  FK coordinates `[x y z] = [col row slice]`, quaternions `[w x y z]`, the head is the last module.
* `core/` needs only numpy + scipy (no ROS), so it can be imported from any Python code:
  ```python
  from vpass3d_planner.core import make_config, load_map, run_offline
  cfg = make_config()                                  # = DEMO_VPASS_BIRRT_3D values
  result = run_offline(load_map('MS_3D_synthetic.mat'), cfg)
  ```
* The decisions (VPASS ranking, goal states, Bi-RRT, objective, stop rules, recovery) follow
  the MATLAB code line by line. Paths are not identical number-for-number, because MATLAB's and
  numpy's random generators differ (Bi-RRT samples, noise).
* `MS_3D_minotaur.mat` = the MINOTAUR ore body in the MATLAB map format (ore = 0, host rock = 20,
  50x50x50, 0.5 m voxels = 25 m cube). It also runs in the MATLAB code: set
  `inputFile` to it and `startHeadVoxel` to `[8 21 15]`. To rebuild it:
  `ros2 run vpass3d_planner convert_minotaur <path>/env.npz --out MS_3D_minotaur.mat`.

## 2. Build

```bash
sudo apt install python3-scipy python3-matplotlib ros-humble-ros-gz-bridge
mkdir -p ~/vpass_ws/src && cd ~/vpass_ws/src
# copy (unzip) the vpass3d_planner folder here
cd ~/vpass_ws && colcon build --packages-select vpass3d_planner
source install/setup.bash
```
After editing any file run `colcon build` again (or build with `--symlink-install`).

## 3. Offline run (no Gazebo, like running the MATLAB demo)

```bash
ros2 run vpass3d_planner run_offline                       # MS_3D_synthetic.mat, DEMO settings
ros2 run vpass3d_planner run_offline --minotaur --steps 300  # MINOTAUR ore body
```
Prints the same lines as the MATLAB demo, saves `~/vpass3d_results/vpass3d_<time>.npz` and shows
the 3-D figure. `plot_results <file.npz> --video out.mp4` makes the replay video.

## 4. Gazebo point-mass simulation

**What the point mass is:** a 1 kg sphere = the snake's **head** (where the probe is). The planner
keeps the whole 12-module snake model (collision checks, body sensors) and the sphere follows the
head of every planned configuration. It is moved by **forces** (F = m a) on three prismatic
sliders (x, y, z). Gravity is off and it has no collisions, so it moves freely through the rock in 3-D.
The ore mesh is only visual. As in MATLAB, the planner keeps the robot out of the ore. Joint
damping acts as rock drag, so the robot stops when it stops pushing.

**Sensors**
* *Magnetic-susceptibility probe*: `geo_probe_node` reads the 3-D map around the **true** sphere
  position from Gazebo (head) and at the body-module positions relative to it.
* *IMU* on the sphere (Gazebo IMU sensor, with noise + bias).
* *Odometry* (optional, `config/params_odometry.yaml`): the velocity the actuators report, as a
  real robot would get it from its pusher speed / stroke. It is the Gazebo velocity with 2 % slip
  (the robot moves 2 % less than reported) and a little noise.
* *Beacons* (optional, off): absolute position fixes every 60 s with 0.15 m error
  (`beacons.enabled` in `params_odometry.yaml`).
* No cameras or lidar.

**Localisation switch** (`localization_mode` in `config/params.yaml`)
* `ekf`: IMU + control-model EKF (`ekf.py`; state = position, velocity, accelerometer bias;
  the known force gives the expected acceleration; zero-velocity updates while it stands still;
  plus the odometry / beacon updates when they are enabled).
  The controller and the map registration use the estimate, so drift appears in the map.
  With the IMU only the estimate drifts by metres over a long run (about 3 m after 7 h);
  with odometry it stays at about 0.4 m.
* `matlab`: Gazebo true pose + the MATLAB noise model (`localizationPositionNoiseStd`, ...).

**Run** (two terminals, after `source ~/vpass_ws/install/setup.bash`):
```bash
# terminal 1: Gazebo + bridge + probe + RViz (the world is built from params.yaml)
ros2 launch vpass3d_planner vpass3d_sim.launch.py
# terminal 2: the planner / controller
ros2 run vpass3d_planner explorer_node --ros-args \
    --params-file $(ros2 pkg prefix vpass3d_planner)/share/vpass3d_planner/config/params.yaml
```
Other settings: replace `params.yaml` in the `explorer_node` command with
* `params_odometry.yaml`: EKF with IMU + odometry (recommended for long runs),
* `params_dirs21.yaml`: the 21 search directions of the older MATLAB demo (instead of 26).

Switch to MATLAB-style localisation:
add `-p localization_mode:=matlab` to the `explorer_node` command (Gazebo does not need restarting).

Stop with **Ctrl+C** in terminal 2: the results so far are saved, printed and plotted. A finished
run does the same on its own. Files: `~/vpass3d_results/vpass3d_gz_<time>.npz`, `.png` (3-D map with
true and estimated head paths, sensed ore, inferred ore interior) and `_loc_error.png`.

**RViz** shows the measured ore (red), measured host rock (faint grey), inferred ore interior
(orange), the snake body (blue), the planned head path (green), stage/frontier, and the true
(black) and EKF (blue) paths.

Plot a finished run: `ros2 run vpass3d_planner plot_results ~/vpass3d_results/<file>.npz`
(marks START and END with their voxels).

Before a new run, stop the previous one with Ctrl+C in both terminals. On a shared PC do **not**
use `pkill`: it also kills other people's simulations. If several simulations run at the same
time, give each one its own `export ROS_DOMAIN_ID=<n>` and `export IGN_PARTITION=<name>`
(in both terminals) so they never see each other's topics.

## 5. When does a run stop?

In the Gazebo simulation (`params.yaml`, simulation section) a run stops at the first of:
* `stop_at_ore_surface_fraction: 0.95`: 95 % of the TRUE ore surface has been measured
  (uses the ground truth, for evaluation),
* `stall_minutes: 30`: the measured ore surface has not grown for 30 min,
* `max_run_minutes: 240`: 4 hours in total,
* or one of the MATLAB stop rules below. Set a value to 0 to switch that rule off.

The MATLAB stop rules are kept: coverage target, no motion, no head progress, and `maxMotionSteps`
(now 100000, a safety limit only). Two **optional** rules (`planner.stopWhenVeinMapped: true`,
off by default) stop the run when the vein has been mapped, using only what the robot measured:
* `vein_mapped`: for `veinMappedPatience` (3) replans in a row, no reachable unknown voxel touches
  measured ore, so the outline of the ore found so far is closed.
* `vein_mapped_stalled`: no new ore voxel was measured in the last `veinStallReplans` (100)
  replans. The remaining ore frontiers exist on the map, but the snake cannot plan a route to them.

(They stopped runs too early on MINOTAUR, so they are off.) Offline: `run_offline --stop-when-mapped`.
Note: an ore body that was never touched cannot be known to the robot, so these rules end the run
when the ore it found is mapped, not necessarily every ore body in the map.

## 6. Things to know

* **Speed**: one replan is about 1-4 s of planning in Python, plus the motion time in Gazebo. The
  MINOTAUR ore surface is about 3000 voxels, so a full run takes hours. Use Ctrl+C whenever you want
  a result. Lower `planner.maxMotionSteps` for shorter runs.
* **3-D encircling**: VPASS ranks the unknown voxels that touch the most known ore first, so the
  head creeps over the ore *surface* (in 3-D this is a surface, not one loop). The interior is
  never entered on purpose. It is filled in by inference (`core/inference.py`: unknown pockets
  enclosed mostly by measured ore).
* **Crossing the ore**: with the MATLAB settings (12 modules, 2 goal poses per stage) a strict
  vein-free route is often not found next to a solid ore body, and the planner then uses its
  known-vein fallback (as the MATLAB code does). A shorter snake (`nModules: 6`) avoids the ore
  completely but maps much more slowly. Everything is in `params.yaml`.
* Changing `voxel_size`, `map_file` or `planner.startHeadVoxel` changes the world too. The launch
  file rebuilds it into `~/.ros/vpass3d/` every time.

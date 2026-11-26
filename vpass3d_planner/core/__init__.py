"""Pure-Python library (numpy + scipy, no ROS needed).

    from vpass3d_planner.core import make_config, load_map, run_offline
    cfg = make_config()                      # DEMO_VPASS_BIRRT_3D values
    truth = load_map('MS_3D_synthetic.mat')
    result = run_offline(truth, cfg)
"""
from .config import DEFAULTS, DEMO, make_config
from .explorer import Explorer, OfflineExecutor, localize_from_initial, read_blocks, run_offline
from .kinematics import fk_centers, straight_initial_q, xyz_to_voxel
from .mapio import cells_to_world, load_map, world_to_cells
from .step import vpass_birrt_3d_step
from .vpass import select_frontier

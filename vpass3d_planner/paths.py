"""Locate files installed with the package (data/, config/, launch/)."""
import os


def share_dir():
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory('vpass3d_planner')
    except Exception:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def data_file(name):
    """'' or a bare file name -> the packaged data file; paths are kept."""
    if not name:
        name = 'MS_3D_minotaur.mat'
    name = os.path.expanduser(name)
    if os.path.isabs(name) or os.path.exists(name):
        return name
    for d in (os.path.join(share_dir(), 'data'),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return os.path.abspath(p)
    return name

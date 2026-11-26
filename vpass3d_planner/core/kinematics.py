"""Orthogonal-joint snake kinematics (port of snake3d_forward_kinematics.m).

Conventions kept from the MATLAB code
-------------------------------------
* A robot state is q = [x y z qw qx qy qz theta_1 ... theta_{n-1}].
* xyz are in voxel units and map to voxel indices as [row col slice] =
  [y x z]; voxel indices are 1-based (MATLAB style) everywhere in the API.
* Quaternions are [w x y z].
* Standard DH chain, A_i = RotZ(theta_i) TransZ(d) TransX(a) RotX(alpha),
  a = linkLengthCells, d = 0, alpha = dhTwist (pi/2 -> orthogonal joints).
* The head is the last module centre.
"""
import numpy as np


def mround(x):
    """MATLAB round(): halves are rounded away from zero."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_to_rotm(q):
    """Rotation matrix of [w x y z] quaternion(s); works on (..., 4)."""
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_multiply(a, b):
    """Hamilton product of two [w x y z] quaternions (not normalised)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    w = a[0] * b[0] - a[1:] @ b[1:]
    v = a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])
    return np.concatenate([[w], v])


def quat_conj(a):
    a = np.asarray(a, dtype=float)
    return np.concatenate([[a[0]], -a[1:]])


def quat_slerp(a, b, t):
    """Slerp from a to b for every t in the 1-D array t -> (len(t), 4)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = float(a @ b)
    if d < 0:
        b = -b
        d = -d
    d = min(1.0, max(-1.0, d))
    t = np.atleast_1d(np.asarray(t, dtype=float))[:, None]
    if d > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q, axis=1, keepdims=True)
    ang = np.arccos(d)
    return (np.sin((1 - t) * ang) * a + np.sin(t * ang) * b) / np.sin(ang)


def n_dof(cfg):
    return 7 + int(cfg['nModules']) - 1


def fk_centers(Q, cfg):
    """Module centres for one state (n,) -> (M,3) or a batch (P,n) -> (P,M,3)."""
    Q = np.asarray(Q, dtype=float)
    single = Q.ndim == 1
    Q = np.atleast_2d(Q)
    P = Q.shape[0]
    nj = Q.shape[1] - 7
    a = float(cfg['linkLengthCells'])
    alpha = np.asarray(cfg['dhTwist'], dtype=float).ravel()
    if alpha.size == 1:
        alpha = np.full(nj, alpha[0])
    T = np.zeros((P, 4, 4))
    T[:, :3, :3] = quat_to_rotm(Q[:, 3:7])
    T[:, :3, 3] = Q[:, :3]
    T[:, 3, 3] = 1.0
    centers = np.empty((P, nj + 1, 3))
    centers[:, 0] = Q[:, :3]
    A = np.zeros((P, 4, 4))
    A[:, 3, 3] = 1.0
    for i in range(nj):
        th = Q[:, 7 + i]
        ct, st = np.cos(th), np.sin(th)
        ca, sa = np.cos(alpha[i]), np.sin(alpha[i])
        A[:, 0, 0] = ct
        A[:, 0, 1] = -st * ca
        A[:, 0, 2] = st * sa
        A[:, 0, 3] = a * ct
        A[:, 1, 0] = st
        A[:, 1, 1] = ct * ca
        A[:, 1, 2] = -ct * sa
        A[:, 1, 3] = a * st
        A[:, 2, 0] = 0.0
        A[:, 2, 1] = sa
        A[:, 2, 2] = ca
        A[:, 2, 3] = 0.0
        T = T @ A
        centers[:, i + 1] = T[:, :3, 3]
    return centers[0] if single else centers


def head_xyz(q, cfg):
    return fk_centers(q, cfg)[-1]


def xyz_to_voxel(xyz, sz):
    """[x y z] -> clamped 1-based voxel [row col slice] (MATLAB xyzToVoxel)."""
    xyz = np.asarray(xyz, dtype=float)
    v = mround(np.array([xyz[1], xyz[0], xyz[2]])).astype(int)
    return np.clip(v, 1, np.asarray(sz)).astype(int)


def straight_initial_q(start_head_voxel, cfg):
    """Straight snake along +x whose head sits on start_head_voxel [r c z]."""
    n = int(cfg['nModules'])
    h = np.asarray(start_head_voxel, dtype=float)
    base = [h[1] - (n - 1) * float(cfg['linkLengthCells']), h[0], h[2]]
    return np.concatenate([base, [1.0, 0.0, 0.0, 0.0], np.zeros(n - 1)])

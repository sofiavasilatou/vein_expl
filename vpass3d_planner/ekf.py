"""3-D point-mass Kalman filter: IMU dead reckoning + control model.

State x = [p (3), v (3), b (3)]  (position, velocity, accelerometer bias),
world frame (the probe does not rotate, gravity is 0).

* predict(a_imu, dt):   p += v dt + a dt^2/2, v += a dt, a = a_imu - b
* update_control(...):  the applied force is known, so the expected
                        acceleration is (F - c v)/m;  a_imu - (F - c v)/m = b
                        -> observes the accelerometer bias
* update_zupt():        zero-velocity update while the robot stands still
                        (it stops to plan; rock damping holds it)
* update_velocity():    odometry from the actuators (pusher speed / stroke)
* update_position():    absolute fix, e.g. through-the-earth magnetic beacons
Without the last two, position is never measured and drifts.
"""
import numpy as np


class PointMassEKF:
    def __init__(self, p0, acc_noise=0.05, bias_walk=0.002, zupt_std=0.01, control_std=0.15,
                 mass=1.0, damping=0.0):
        self.x = np.zeros(9)
        self.x[:3] = p0
        self.P = np.diag([1e-6] * 3 + [1e-6] * 3 + [0.02 ** 2] * 3)
        self.qa = acc_noise ** 2
        self.qb = bias_walk ** 2
        self.r_zupt = zupt_std ** 2
        self.r_ctrl = control_std ** 2
        self.m = float(mass)
        self.c = float(damping)

    @property
    def p(self):
        return self.x[:3].copy()

    @property
    def v(self):
        return self.x[3:6].copy()

    @property
    def b(self):
        return self.x[6:9].copy()

    def predict(self, a_imu, dt):
        if dt <= 0 or dt > 0.5:
            return
        I = np.eye(3)
        a = np.asarray(a_imu, float) - self.x[6:9]
        self.x[:3] += self.x[3:6] * dt + 0.5 * a * dt * dt
        self.x[3:6] += a * dt
        F = np.eye(9)
        F[0:3, 3:6] = I * dt
        F[0:3, 6:9] = -0.5 * I * dt * dt
        F[3:6, 6:9] = -I * dt
        G = np.vstack([0.5 * I * dt * dt, I * dt, np.zeros((3, 3))])
        Q = G @ G.T * self.qa
        Q[6:9, 6:9] += I * self.qb * dt
        self.P = F @ self.P @ F.T + Q

    def _update(self, H, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ H) @ self.P

    def update_control(self, a_imu, force):
        """a_imu - (F - c v)/m = b + noise  (linearised in v)."""
        H = np.zeros((3, 9))
        H[:, 6:9] = np.eye(3)
        H[:, 3:6] = -np.eye(3) * self.c / self.m
        z = np.asarray(a_imu, float) - np.asarray(force, float) / self.m
        self._update(H, z, np.eye(3) * self.r_ctrl)

    def update_zupt(self):
        H = np.zeros((3, 9))
        H[:, 3:6] = np.eye(3)
        self._update(H, np.zeros(3), np.eye(3) * self.r_zupt)

    def update_velocity(self, v_meas, std):
        H = np.zeros((3, 9))
        H[:, 3:6] = np.eye(3)
        self._update(H, np.asarray(v_meas, float), np.eye(3) * std ** 2)

    def update_position(self, p_meas, std):
        H = np.zeros((3, 9))
        H[:, 0:3] = np.eye(3)
        self._update(H, np.asarray(p_meas, float), np.eye(3) * std ** 2)

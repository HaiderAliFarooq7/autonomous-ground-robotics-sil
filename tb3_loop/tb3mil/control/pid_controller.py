import numpy as np


class PIDController:
    def __init__(self, kp_v, ki_v, kd_v, kp_w, ki_w, kd_w,
                 dt=0.05, v_max=0.26, w_max=1.82, integral_limit=5.0):
        self.kp_v, self.ki_v, self.kd_v = kp_v, ki_v, kd_v
        self.kp_w, self.ki_w, self.kd_w = kp_w, ki_w, kd_w
        self.dt = dt
        self.v_max = v_max
        self.w_max = w_max
        self.int_lim = integral_limit
        self._int_v = self._int_w = 0.0
        self._prev_ev = self._prev_ew = 0.0

    def compute(self, state, ref):
        x, y, theta = state[0], state[1], state[2]
        xd, yd, thetad = ref[0], ref[1], ref[2]

        dist = np.hypot(xd - x, yd - y)
        ev = dist * np.sign(np.cos(thetad - theta) + 1e-9)

        ew = np.arctan2(yd - y, xd - x) - theta
        ew = np.arctan2(np.sin(ew), np.cos(ew))

        self._int_v = np.clip(self._int_v + ev * self.dt, -self.int_lim, self.int_lim)
        v_cmd = (self.kp_v * ev * max(0.0, np.cos(ew))
                 + self.ki_v * self._int_v
                 + self.kd_v * (ev - self._prev_ev) / self.dt)
        self._prev_ev = ev

        self._int_w = np.clip(self._int_w + ew * self.dt, -self.int_lim, self.int_lim)
        w_cmd = (self.kp_w * ew
                 + self.ki_w * self._int_w
                 + self.kd_w * (ew - self._prev_ew) / self.dt)
        self._prev_ew = ew

        return np.array([np.clip(v_cmd, -self.v_max, self.v_max),
                         np.clip(w_cmd, -self.w_max, self.w_max)])

    def reset(self):
        self._int_v = self._int_w = 0.0
        self._prev_ev = self._prev_ew = 0.0

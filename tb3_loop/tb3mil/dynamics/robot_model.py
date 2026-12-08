import numpy as np


class DifferentialDriveRobot:
    def __init__(self, m=1.0, Iz=0.01, L=0.16, r=0.033, bv=0.1, bw=0.01,
                 kv=8.0, kw=8.0, a_max=1.0, alpha_max=4.0, dt=0.05,
                 v_max=0.26, w_max=1.82, wheel_max=0.35):
        self.m = m
        self.Iz = Iz
        self.L = L
        self.r = r
        self.bv = bv
        self.bw = bw
        self.kv = kv
        self.kw = kw
        self.a_max = a_max
        self.alpha_max = alpha_max
        self.dt = dt
        self.v_max = v_max
        self.w_max = w_max
        self.wheel_max = wheel_max

    def _limit_command(self, u):
        v_cmd = float(np.clip(u[0], -self.v_max, self.v_max))
        w_cmd = float(np.clip(u[1], -self.w_max, self.w_max))
        wheel = abs(v_cmd) + abs(w_cmd) * self.L / 2
        if wheel > self.wheel_max:
            s = self.wheel_max / wheel
            v_cmd *= s
            w_cmd *= s
        return v_cmd, w_cmd

    def forces(self, state, v_cmd, w_cmd):
        v, w = state[3], state[4]
        F = np.clip(self.m * self.kv * (v_cmd - v), -self.m * self.a_max, self.m * self.a_max)
        tau = np.clip(self.Iz * self.kw * (w_cmd - w), -self.Iz * self.alpha_max, self.Iz * self.alpha_max)
        return F, tau

    def wheel_torques(self, F, tau):
        tau_R = self.r * (F / 2 + tau / self.L)
        tau_L = self.r * (F / 2 - tau / self.L)
        return tau_L, tau_R

    def _dynamics(self, state, F, tau):
        _, _, theta, v, omega = state
        return np.array([
            v * np.cos(theta),
            v * np.sin(theta),
            omega,
            (F - self.bv * v) / self.m,
            (tau - self.bw * omega) / self.Iz,
        ])

    def step(self, state, u):
        v_cmd, w_cmd = self._limit_command(u)
        F, tau = self.forces(state, v_cmd, w_cmd)
        dt = self.dt
        k1 = self._dynamics(state, F, tau)
        k2 = self._dynamics(state + dt / 2 * k1, F, tau)
        k3 = self._dynamics(state + dt / 2 * k2, F, tau)
        k4 = self._dynamics(state + dt * k3, F, tau)
        ns = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        ns[2] = np.arctan2(np.sin(ns[2]), np.cos(ns[2]))
        ns[3] = np.clip(ns[3], -self.v_max, self.v_max)
        ns[4] = np.clip(ns[4], -self.w_max, self.w_max)
        return ns

    def wheel_velocities(self, v, omega):
        return v - omega * self.L / 2, v + omega * self.L / 2

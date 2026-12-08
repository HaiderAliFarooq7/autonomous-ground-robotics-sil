import numpy as np
from tb3mil.control.pid_controller import PIDController
from tb3mil.control.mpc_controller import MPCController


class PathFollower:
    def __init__(self, dt=0.05, v_max=0.26, w_max=1.82, reach_tol=0.15,
                 final_tol=0.06, timeout=90.0, mode='pid'):
        self.mode = mode
        self.dt = dt
        self.reach_tol = reach_tol
        self.final_tol = final_tol
        self.timeout = timeout
        self.pid = PIDController(kp_v=2.0, ki_v=0.05, kd_v=0.05,
                                 kp_w=3.0, ki_w=0.1, kd_w=0.1,
                                 dt=dt, v_max=v_max, w_max=w_max)
        self.mpc = MPCController(v_max=v_max, w_max=w_max, dt=dt) if mode == 'mpc' else None
        self.traj = None
        self.ref_idx = 0
        self.elapsed = 0.0
        self.active = False

    def set_path(self, traj):
        self.traj = np.asarray(traj, dtype=float)
        self.ref_idx = 0
        self.elapsed = 0.0
        self.pid.reset()
        if self.mpc:
            self.mpc.reset()
        self.active = len(self.traj) > 0

    def step(self, x, y, yaw):
        if not self.active:
            return 0.0, 0.0, 'idle'
        n = len(self.traj)
        while self.ref_idx < n:
            tol = self.final_tol if self.ref_idx == n - 1 else self.reach_tol
            if np.hypot(x - self.traj[self.ref_idx][0], y - self.traj[self.ref_idx][1]) >= tol:
                break
            self.ref_idx += 1
        if self.ref_idx >= n:
            self.active = False
            return 0.0, 0.0, 'done'
        self.elapsed += self.dt
        if self.elapsed > self.timeout:
            self.active = False
            return 0.0, 0.0, 'timeout'
        state = np.array([x, y, yaw, 0.0, 0.0])
        if self.mpc:
            u = self.mpc.compute(state, self.traj[self.ref_idx:self.ref_idx + 120])
        else:
            u = self.pid.compute(state, self.traj[self.ref_idx])
        return float(u[0]), float(u[1]), 'running'

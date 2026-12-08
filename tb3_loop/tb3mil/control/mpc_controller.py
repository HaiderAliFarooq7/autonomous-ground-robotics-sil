import numpy as np
from scipy.optimize import minimize


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class MPCController:
    def __init__(self, N=20, Q=None, R=None, P=None, v_max=0.26, w_max=1.82, dt=0.05,
                 v_ref=0.22, v_min_ref=0.08, rot_thresh=1.0, kp_rot=2.5, Rd=None):
        self.N = N
        self.dt = dt
        self.Q = Q if Q is not None else np.diag([40.0, 40.0, 8.0])
        self.R = R if R is not None else np.diag([0.5, 0.05])
        self.P = P if P is not None else 4 * self.Q
        self.v_max = v_max
        self.w_max = w_max
        self.v_ref = v_ref
        self.v_min_ref = v_min_ref
        self.rot_thresh = rot_thresh
        self.kp_rot = kp_rot
        self.last_solve_ok = True

    def reset(self):
        self.last_solve_ok = True

    def _reference(self, x, ref):
        pts = np.asarray(ref, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        if pts.shape[1] < 3:
            pts = np.hstack([pts, np.zeros((len(pts), 1))])
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        remaining = s[-1]
        v_ref = float(np.clip(1.2 * remaining + self.v_min_ref, self.v_min_ref, self.v_ref))
        targets = np.arange(self.N + 1) * v_ref * self.dt
        targets = np.minimum(targets, s[-1])
        rx = np.interp(targets, s, pts[:, 0])
        ry = np.interp(targets, s, pts[:, 1])
        th = np.unwrap(pts[:, 2])
        rth = np.interp(targets, s, th)
        if len(pts) > 1 and s[-1] > 1e-6:
            heading = np.arctan2(pts[min(len(pts) - 1, 3), 1] - pts[0, 1],
                                 pts[min(len(pts) - 1, 3), 0] - pts[0, 0])
        else:
            heading = rth[0]
        return rx, ry, rth, v_ref, heading

    def compute(self, state, ref):
        x0 = np.asarray(state[:3], dtype=float)
        rx, ry, rth, v_ref, heading = self._reference(x0, ref)
        pts_end = np.asarray(ref, dtype=float).reshape(-1, np.asarray(ref).shape[-1])[-1]
        dist = np.hypot(rx[0] - x0[0], ry[0] - x0[1])
        if dist > 0.15:
            to_ref = np.arctan2(ry[0] - x0[1], rx[0] - x0[0])
            if abs(wrap(to_ref - x0[2])) > self.rot_thresh:
                w = float(np.clip(self.kp_rot * wrap(to_ref - x0[2]), -self.w_max, self.w_max))
                return np.array([0.0, w])
        N, dt = self.N, self.dt
        rth = np.unwrap(rth)
        w_ref = np.diff(rth) / dt
        w_ref = np.clip(w_ref, -self.w_max, self.w_max)
        e0 = np.array([x0[0] - rx[0], x0[1] - ry[0], wrap(x0[2] - rth[0])])
        nx, nu = 3, 2
        Phi = np.zeros((nx * N, nx))
        Gam = np.zeros((nx * N, nu * N))
        A_prod = np.eye(nx)
        As, Bs = [], []
        for k in range(N):
            c, s_ = np.cos(rth[k]), np.sin(rth[k])
            A = np.array([[1, 0, -v_ref * s_ * dt], [0, 1, v_ref * c * dt], [0, 0, 1]])
            B = np.array([[c * dt, 0], [s_ * dt, 0], [0, dt]])
            As.append(A)
            Bs.append(B)
        for k in range(N):
            A_prod = As[k] @ A_prod
            Phi[nx * k:nx * (k + 1)] = A_prod
            for j in range(k + 1):
                M = Bs[j]
                for i in range(j + 1, k + 1):
                    M = As[i] @ M
                Gam[nx * k:nx * (k + 1), nu * j:nu * (j + 1)] = M
        Qb = np.zeros((nx * N, nx * N))
        final_phase = np.hypot(pts_end[0] - x0[0], pts_end[1] - x0[1]) < 0.3
        for k in range(N):
            Qk = self.P if k == N - 1 else self.Q
            if final_phase:
                Qk = Qk.copy()
                Qk[2, 2] = 0.1
            Qb[nx * k:nx * (k + 1), nx * k:nx * (k + 1)] = Qk
        Rb = np.kron(np.eye(N), self.R)
        H = Gam.T @ Qb @ Gam + Rb
        f = Gam.T @ Qb @ (Phi @ e0)
        H = 0.5 * (H + H.T)
        lo = np.tile([-v_ref, -self.w_max - 0.0], N).astype(float)
        hi = np.tile([self.v_max - v_ref, self.w_max], N).astype(float)
        lo[1::2] = -self.w_max - w_ref
        hi[1::2] = self.w_max - w_ref
        lo[0::2] = 0.0 - v_ref
        bounds = list(zip(lo, hi))
        res = minimize(lambda z: 0.5 * z @ H @ z + f @ z, np.zeros(nu * N), jac=lambda z: H @ z + f,
                       method='L-BFGS-B', bounds=bounds, options={'maxiter': 300, 'ftol': 1e-12, 'gtol': 1e-8})
        self.last_solve_ok = bool(res.success) or res.nit > 0
        du = res.x[:2]
        v = float(np.clip(v_ref + du[0], 0.0, self.v_max))
        w = float(np.clip(w_ref[0] + du[1], -self.w_max, self.w_max))
        return np.array([v, w])

import numpy as np
from scipy.optimize import minimize


class MPCController:
    def __init__(self, N=10, Q=None, R=None, P=None, v_max=0.26, w_max=1.82, dt=0.05):
        self.N = N
        self.dt = dt
        self.Q = Q if Q is not None else np.diag([10.0, 10.0, 5.0])
        self.R = R if R is not None else np.diag([1.0, 0.5])
        self.P = P if P is not None else 10 * self.Q
        self.v_max = v_max
        self.w_max = w_max
        self._u0 = np.zeros(2 * N)

    def _predict(self, x0, U):
        X = np.zeros((self.N + 1, 3))
        X[0] = x0
        for k in range(self.N):
            v, w = U[2 * k], U[2 * k + 1]
            X[k + 1, 0] = X[k, 0] + v * np.cos(X[k, 2]) * self.dt
            X[k + 1, 1] = X[k, 1] + v * np.sin(X[k, 2]) * self.dt
            X[k + 1, 2] = X[k, 2] + w * self.dt
        return X

    def _cost(self, U, x0, refs):
        X = self._predict(x0, U)
        J = 0.0
        for k in range(self.N):
            e = X[k] - refs[k]
            e[2] = np.arctan2(np.sin(e[2]), np.cos(e[2]))
            u = U[2 * k:2 * k + 2]
            J += e @ self.Q @ e + u @ self.R @ u
        e_T = X[self.N] - refs[self.N]
        e_T[2] = np.arctan2(np.sin(e_T[2]), np.cos(e_T[2]))
        return J + e_T @ self.P @ e_T

    def compute(self, state, ref):
        x0 = state[:3]
        if ref.ndim == 1:
            refs = np.tile(ref[:3], (self.N + 1, 1))
        else:
            refs = ref[:self.N + 1, :3]
            if len(refs) < self.N + 1:
                pad = np.tile(refs[-1], (self.N + 1 - len(refs), 1))
                refs = np.vstack([refs, pad])
        bds = [(-self.v_max, self.v_max), (-self.w_max, self.w_max)] * self.N
        res = minimize(self._cost, self._u0, args=(x0, refs),
                       method='SLSQP', bounds=bds,
                       options={'maxiter': 100, 'ftol': 1e-6})
        self._u0 = np.roll(res.x, -2)
        self._u0[-2:] = res.x[-2:]
        return np.array([np.clip(res.x[0], -self.v_max, self.v_max),
                         np.clip(res.x[1], -self.w_max, self.w_max)])

    def reset(self):
        self._u0 = np.zeros(2 * self.N)

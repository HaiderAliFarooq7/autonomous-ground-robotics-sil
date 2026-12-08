import numpy as np
from scipy.interpolate import splprep, splev


class BSplineTrajectoryGenerator:
    def __init__(self, degree=3, spacing=0.02, min_samples=50):
        self.degree = degree
        self.spacing = spacing
        self.min_samples = min_samples

    def generate(self, waypoints, dt=None):
        pts = [tuple(map(float, w[:2])) for w in waypoints]
        wps = [pts[0]]
        for p in pts[1:]:
            if np.hypot(p[0] - wps[-1][0], p[1] - wps[-1][1]) > 1e-6:
                wps.append(p)
        wps = np.array(wps, dtype=float)
        if len(wps) == 1:
            return np.array([[wps[0, 0], wps[0, 1], 0.0]])
        k = min(self.degree, len(wps) - 1)
        tck, u = splprep([wps[:, 0], wps[:, 1]], k=k, s=0)
        length = float(np.sum(np.hypot(np.diff(wps[:, 0]), np.diff(wps[:, 1]))))
        n = max(self.min_samples, int(length / self.spacing))
        u_fine = np.linspace(0, 1, n)
        x_fine, y_fine = splev(u_fine, tck)
        dx, dy = splev(u_fine, tck, der=1)
        theta = np.arctan2(dy, dx)
        return np.column_stack([x_fine, y_fine, theta])

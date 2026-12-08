"""Lidar occupancy-grid mapper (log-odds ray casting) with known robot pose (from TF).
Pure numpy so it can be unit-tested without ROS."""
import math

import numpy as np


class GridMapper:
    def __init__(self, x0, y0, x1, y1, res=0.05, l_occ=0.85, l_free=0.4, lmin=-4.0, lmax=4.0):
        self.res, self.x0, self.y0 = res, x0, y0
        self.W = int(math.ceil(round((x1 - x0) / res, 6)))
        self.H = int(math.ceil(round((y1 - y0) / res, 6)))
        self.lo = np.zeros((self.H, self.W), np.float32)
        self.l_occ, self.l_free, self.lmin, self.lmax = l_occ, l_free, lmin, lmax
        self.scans = 0

    def cell(self, x, y):
        return np.floor((y - self.y0) / self.res).astype(int), np.floor((x - self.x0) / self.res).astype(int)

    def update(self, x, y, yaw, angle_min, angle_inc, ranges, rmin=0.12, rmax=3.5):
        r = np.asarray(ranges, np.float32)
        ang = yaw + angle_min + np.arange(len(r)) * angle_inc
        hit = np.isfinite(r) & (r >= rmin) & (r < rmax * 0.99)
        rr = np.where(np.isfinite(r), np.clip(r, 0, rmax), 0.0)   # NaN/inf = no return: unknown, never clear free space (avoids seeing through walls)
        step = self.res * 0.5
        n = int(rmax / step) + 1
        s = np.arange(n, dtype=np.float32) * step
        m = s[None, :] < (rr[:, None] - self.res)
        px = x + np.cos(ang)[:, None] * s[None, :]
        py = y + np.sin(ang)[:, None] * s[None, :]
        iy, ix = self.cell(px[m], py[m])
        inb = (iy >= 0) & (iy < self.H) & (ix >= 0) & (ix < self.W)
        free = np.unique(iy[inb] * self.W + ix[inb])
        self.lo.flat[free] -= self.l_free
        ex, ey = x + np.cos(ang[hit]) * r[hit], y + np.sin(ang[hit]) * r[hit]
        jy, jx = self.cell(ex, ey)
        ib = (jy >= 0) & (jy < self.H) & (jx >= 0) & (jx < self.W)
        occ = np.unique(jy[ib] * self.W + jx[ib])
        self.lo.flat[occ] += self.l_occ + self.l_free      # cancel the free update on the same cell
        np.clip(self.lo, self.lmin, self.lmax, out=self.lo)
        self.scans += 1

    def grid(self):
        """int8 occupancy: -1 unknown, 0 free, 100 occupied."""
        g = np.full(self.lo.shape, -1, np.int8)
        g[self.lo < -0.4] = 0
        g[self.lo > 0.6] = 100
        return g

    def save(self, path_prefix):
        g = self.grid()
        img = np.full(g.shape, 205, np.uint8)
        img[g == 0] = 254
        img[g == 100] = 0
        img = img[::-1]
        with open(path_prefix + '.pgm', 'wb') as f:
            f.write(b'P5\n%d %d\n255\n' % (self.W, self.H))
            f.write(img.tobytes())
        import os
        with open(path_prefix + '.yaml', 'w') as f:
            f.write('image: %s.pgm\nmode: trinary\nresolution: %s\norigin: [%.3f, %.3f, 0]\nnegate: 0\n'
                    'occupied_thresh: 0.65\nfree_thresh: 0.25\n' % (os.path.basename(path_prefix), self.res, self.x0, self.y0))


def score(mapper, truth, tol_cells=1):
    """truth: int8 grid with same shape/origin (0 free, 100 occupied, -1 unknown).
    Returns coverage of truth-free cells, occupied precision and recall (with +-tol_cells tolerance)."""
    g = mapper.grid()
    from scipy.ndimage import binary_dilation
    t_free = truth == 0
    t_occ_all = truth == 100
    m_occ, m_free = g == 100, g == 0
    st = np.ones((2 * tol_cells + 1,) * 2, bool)
    st1 = np.ones((3, 3), bool)
    t_occ = t_occ_all & binary_dilation(t_free, st1)   # only surfaces a lidar can see
    t_occ_d, m_occ_d = binary_dilation(t_occ, st), binary_dilation(m_occ, st)
    cov = float((m_free | m_occ)[t_free].mean()) if t_free.any() else 0.0
    prec = float(t_occ_d[m_occ].mean()) if m_occ.any() else 0.0
    rec = float(m_occ_d[t_occ].mean()) if t_occ.any() else 0.0
    return dict(coverage=cov, occ_precision=prec, occ_recall=rec)

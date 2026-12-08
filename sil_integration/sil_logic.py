import math
import collections
import numpy as np

from fyp_cfg import CAM

STOP_POINT = (0.55, 0.55)
VIA_POINT = (0.55, -0.55)
START_POINT = (-0.55, -0.55)


def rot_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def intrinsics(cam=CAM):
    f = (cam['width'] / 2.0) / math.tan(cam['hfov'] / 2.0)
    return np.array([[f, 0, cam['width'] / 2.0],
                     [0, f, cam['height'] / 2.0],
                     [0, 0, 1.0]])


def _extrinsics(cam=CAM):
    r_wc = rot_rpy(cam['roll'], cam['pitch'], cam['yaw'])
    c = np.array([cam['x'], cam['y'], cam['z']])
    t_opt = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
    a = t_opt @ r_wc.T
    t = -a @ c
    return a, t


def project_world_point(p, cam=CAM):
    a, t = _extrinsics(cam)
    q = a @ np.asarray(p, dtype=float) + t
    if q[2] <= 1e-6:
        return None
    uvw = intrinsics(cam) @ q
    return uvw[0] / uvw[2], uvw[1] / uvw[2]


def plane_homography_world_to_pixel(cam=CAM, plane_z=0.0):
    a, t = _extrinsics(cam)
    m = np.column_stack([a[:, 0], a[:, 1], a[:, 2] * plane_z + t])
    return intrinsics(cam) @ m


def pixel_to_world_matrix(cam=CAM, plane_z=0.0):
    return np.linalg.inv(plane_homography_world_to_pixel(cam, plane_z))


def pixel_to_map(h_inv, u, v, dx=0.0, dy=0.0):
    p = h_inv @ np.array([u, v, 1.0])
    return p[0] / p[2] + dx, p[1] / p[2] + dy


def calibration_points(cam=CAM, plane_z=0.0):
    pts_world = [(-1.5, -1.0), (1.5, -1.0), (1.5, 1.5), (-1.5, 1.5)]
    pts_pix = [project_world_point((x, y, plane_z), cam) for x, y in pts_world]
    return pts_world, pts_pix


def snap(x, y, step):
    return round(x / step) * step, round(y / step) * step


class OccupancyMap:
    def __init__(self, image, resolution, origin, free_thresh=0.196, negate=0):
        self.img = np.asarray(image)
        self.h, self.w = self.img.shape[:2]
        self.res = float(resolution)
        self.ox, self.oy = float(origin[0]), float(origin[1])
        occ = (255.0 - self.img) / 255.0 if not negate else self.img / 255.0
        self.free = occ < float(free_thresh)

    @classmethod
    def from_yaml(cls, yaml_path):
        import os
        import yaml
        import cv2
        with open(yaml_path) as f:
            meta = yaml.safe_load(f)
        img_path = meta['image']
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(img_path)
        return cls(img, meta['resolution'], meta['origin'],
                   meta.get('free_thresh', 0.196), meta.get('negate', 0))

    def to_cell(self, x, y):
        col = int(math.floor((x - self.ox) / self.res))
        row = self.h - 1 - int(math.floor((y - self.oy) / self.res))
        return row, col

    def is_free(self, x, y, margin=0.0):
        r = int(math.ceil(margin / self.res))
        row, col = self.to_cell(x, y)
        if row - r < 0 or col - r < 0 or row + r >= self.h or col + r >= self.w:
            return False
        win = self.free[row - r:row + r + 1, col - r:col + r + 1]
        if r == 0:
            return bool(win.all())
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disk = (yy * yy + xx * xx) <= r * r
        return bool(win[disk].all())

    def nearest_free(self, x, y, margin=0.2, step=0.25, max_radius=2.0):
        if self.is_free(x, y, margin):
            return x, y
        n = int(max_radius / step)
        best = None
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                px, py = x + i * step, y + j * step
                d = math.hypot(px - x, py - y)
                if d <= max_radius and self.is_free(px, py, margin):
                    if best is None or d < best[0]:
                        best = (d, px, py)
        return None if best is None else (best[1], best[2])


class Track:
    def __init__(self, tid, t, x, y):
        self.id = tid
        self.hist = collections.deque()
        self.x, self.y = x, y
        self.last_seen = t
        self.state = 'UNKNOWN'
        self.speed = 0.0
        self.static_since = None
        self.static_pts = []
        self.flagged = False
        self.add(t, x, y)

    def add(self, t, x, y):
        self.hist.append((t, x, y))
        self.x, self.y = x, y
        self.last_seen = t

    def static_secs(self, t):
        return 0.0 if self.static_since is None else t - self.static_since


class PersonTracker:
    def __init__(self, gate=0.8, lost_after=2.0, window=1.0, static_thr=0.15,
                 run_thr=1.8, stay_secs=5.0, regoal_dist=1.0):
        self.gate = gate
        self.lost_after = lost_after
        self.window = window
        self.static_thr = static_thr
        self.run_thr = run_thr
        self.stay_secs = stay_secs
        self.regoal_dist = regoal_dist
        self.tracks = []
        self.next_id = 1
        self.last_goal = None

    def update(self, t, points):
        self.tracks = [k for k in self.tracks if t - k.last_seen <= self.lost_after]
        free_tracks = list(self.tracks)
        pairs = []
        for ti, k in enumerate(free_tracks):
            for pi, (px, py) in enumerate(points):
                d = math.hypot(px - k.x, py - k.y)
                if d <= self.gate:
                    pairs.append((d, ti, pi))
        pairs.sort()
        used_t, used_p = set(), set()
        for d, ti, pi in pairs:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            free_tracks[ti].add(t, *points[pi])
            self._classify(free_tracks[ti], t)
        for pi, (px, py) in enumerate(points):
            if pi not in used_p:
                k = Track(self.next_id, t, px, py)
                self.next_id += 1
                self.tracks.append(k)
        return [k for k in self.tracks if k.last_seen == t]

    def _classify(self, k, t):
        while len(k.hist) > 1 and t - k.hist[0][0] > self.window:
            k.hist.popleft()
        t0, x0, y0 = k.hist[0]
        t1, x1, y1 = k.hist[-1]
        dt = t1 - t0
        if dt < 0.5 * self.window:
            k.state = 'UNKNOWN'
            k.speed = 0.0
            return
        k.speed = math.hypot(x1 - x0, y1 - y0) / dt
        if k.speed < self.static_thr:
            k.state = 'STATIC'
            if k.static_since is None:
                k.static_since = t0
                k.static_pts = []
            k.static_pts.append((x1, y1))
        else:
            k.state = 'RUNNING' if k.speed >= self.run_thr else 'WALKING'
            k.static_since = None
            k.static_pts = []
            k.flagged = False

    def pop_stay_events(self, t):
        out = []
        for k in self.tracks:
            if k.flagged or k.static_since is None:
                continue
            if k.static_secs(t) < self.stay_secs or not k.static_pts:
                continue
            ax = sum(p[0] for p in k.static_pts) / len(k.static_pts)
            ay = sum(p[1] for p in k.static_pts) / len(k.static_pts)
            if self.last_goal is not None and \
                    math.hypot(ax - self.last_goal[0], ay - self.last_goal[1]) < self.regoal_dist:
                k.flagged = True
                continue
            k.flagged = True
            self.last_goal = (ax, ay)
            out.append((k, ax, ay))
        return out


def standoff_goal(person_xy, robot_xy, standoff):
    px, py = person_xy
    if robot_xy is None or standoff <= 0.0:
        return px, py
    dx, dy = px - robot_xy[0], py - robot_xy[1]
    d = math.hypot(dx, dy)
    if d < 1e-6 or d <= standoff:
        return robot_xy[0], robot_xy[1]
    return px - standoff * dx / d, py - standoff * dy / d


def yaw_to_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


# ---- measured correction of the person-position estimate (replaces the old hand-tuned offset) ----
def fit_correction(est, truth):
    """Least-squares affine map truth ~ A @ est + b. est, truth: (N,2). Falls back to offset-only if N<12."""
    est, truth = np.asarray(est, float), np.asarray(truth, float)
    if len(est) >= 12:
        X = np.hstack([est, np.ones((len(est), 1))])
        sol, *_ = np.linalg.lstsq(X, truth, rcond=None)
        A, b = sol[:2].T, sol[2]
    else:
        A, b = np.eye(2), (truth - est).mean(axis=0)
    return dict(A=[[float(v) for v in r] for r in A], b=[float(v) for v in b])


def apply_correction(calib, x, y):
    if not calib:
        return x, y
    A, b = calib['A'], calib['b']
    return A[0][0] * x + A[0][1] * y + b[0], A[1][0] * x + A[1][1] * y + b[1]

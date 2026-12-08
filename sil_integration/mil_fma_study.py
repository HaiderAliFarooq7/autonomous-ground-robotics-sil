import heapq
import math
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.optimize import lsq_linear

RES = 0.25
N_CELLS = 40
OBSTACLES = [(8, 0, 10, 26), (18, 14, 20, 40), (28, 0, 30, 28), (10, 30, 18, 33)]
START = (1, 1)
GOAL = (37, 36)
MASS, DRAG, FMAX, DT = 1.0, 0.4, 2.0, 0.05


def build_grid():
    g = np.zeros((N_CELLS, N_CELLS), bool)
    for x0, y0, x1, y1 in OBSTACLES:
        g[y0:y1, x0:x1] = True
    inf = g.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            inf |= np.roll(np.roll(g, dy, 0), dx, 1)
    inf[0, :] = inf[-1, :] = inf[:, 0] = inf[:, -1] = True
    inf[START[1], START[0]] = inf[GOAL[1], GOAL[0]] = False
    return inf


def astar(grid, s, g):
    def h(a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)
    openq = [(h(s, g), 0.0, s)]
    came, cost = {s: None}, {s: 0.0}
    while openq:
        _, c, cur = heapq.heappop(openq)
        if cur == g:
            break
        if c > cost[cur]:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                n = (cur[0] + dx, cur[1] + dy)
                if not (0 <= n[0] < N_CELLS and 0 <= n[1] < N_CELLS) or grid[n[1], n[0]]:
                    continue
                if dx and dy and (grid[cur[1], n[0]] or grid[n[1], cur[0]]):
                    continue
                nc = c + math.hypot(dx, dy)
                if nc < cost.get(n, 1e18):
                    cost[n] = nc
                    came[n] = cur
                    heapq.heappush(openq, (nc + h(n, g), nc, n))
    path, cur = [], g
    while cur is not None:
        path.append(cur)
        cur = came[cur]
    return path[::-1]


def line_free(grid, a, b):
    x0, y0, x1, y1 = a[0], a[1], b[0], b[1]
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx, sy = (1 if x1 > x0 else -1), (1 if y1 > y0 else -1)
    err = dx - dy
    while True:
        if grid[y0, x0]:
            return False
        if (x0, y0) == (x1, y1):
            return True
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def prune(grid, path):
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_free(grid, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def smooth(pts, ds=0.02):
    xy = np.array([[(p[0] + 0.5) * RES, (p[1] + 0.5) * RES] for p in pts])
    k = min(3, len(xy) - 1)
    tck, _ = splprep([xy[:, 0], xy[:, 1]], k=k, s=0.0)
    u = np.linspace(0, 1, 4000)
    x, y = splev(u, tck)
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0], np.cumsum(seg)])
    sg = np.arange(0, s[-1], ds)
    return np.column_stack([np.interp(sg, s, x), np.interp(sg, s, y)]), sg


def spline_clear(grid, ref):
    for x, y in ref[::5]:
        cx, cy = int(x / RES), int(y / RES)
        if grid[min(cy, N_CELLS - 1), min(cx, N_CELLS - 1)]:
            return False
    return True


def smooth_checked(grid, pruned, raw):
    cands = [('pruned', pruned)]
    for k in (8, 4, 2, 1):
        sub = raw[::k]
        if sub[-1] != raw[-1]:
            sub = sub + [raw[-1]]
        cands.append(('raw/%d' % k, sub))
    for name, pts in cands:
        ref, sg = smooth(pts)
        if spline_clear(grid, ref):
            return name, ref, sg
    return cands[-1][0], ref, sg


def make_ref(path_xy, ds, v_ref, accel=0.8):
    length = ds * (len(path_xy) - 1)
    s, v, ss, vs = 0.0, 0.0, [], []
    while True:
        ss.append(s)
        vs.append(v)
        if s >= length - 1e-6 and v < 1e-3:
            break
        v = min(v_ref, v + accel * DT, math.sqrt(max(0.0, 2 * accel * (length - s))))
        v = max(v, 0.05) if s < length - 1e-6 else 0.0
        s = min(length, s + v * DT)
    ss = np.array(ss + [length] * 80)
    vs = np.array(vs + [0.0] * 80)
    idx = np.minimum((ss / ds).astype(int), len(path_xy) - 2)
    frac = (ss / ds) - idx
    pos = path_xy[idx] * (1 - frac)[:, None] + path_xy[idx + 1] * frac[:, None]
    tang = path_xy[idx + 1] - path_xy[idx]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    return pos, tang * vs[:, None]


def plant_step(state, force):
    def f(x, u):
        return np.array([x[2], x[3], (u[0] - DRAG * x[2]) / MASS, (u[1] - DRAG * x[3]) / MASS])
    k1 = f(state, force)
    k2 = f(state + 0.5 * DT * k1, force)
    k3 = f(state + 0.5 * DT * k2, force)
    k4 = f(state + DT * k3, force)
    return state + DT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


class PID:
    def __init__(self, kp=12.0, ki=0.5, kd=7.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i = np.zeros(2)
        self.prev = None

    def __call__(self, state, ref_p, ref_v, k, pos, vel):
        e = ref_p[k] - state[:2]
        self.i = np.clip(self.i + e * DT, -2.0, 2.0)
        de = (ref_v[k] - state[2:])
        return np.clip(MASS * (self.kp * e + self.ki * self.i + self.kd * de), -FMAX, FMAX)


class PIDFF(PID):
    def __call__(self, state, ref_p, ref_v, k, pos, vel):
        base = PID.__call__(self, state, ref_p, ref_v, k, pos, vel)
        k1 = min(k + 1, len(ref_v) - 1)
        acc = (ref_v[k1] - ref_v[k]) / DT
        return np.clip(base + MASS * acc + DRAG * ref_v[k], -FMAX, FMAX)


class MPC:
    def __init__(self, horizon=30, qp=60.0, qv=6.0, r=0.02):
        self.n = horizon
        a = np.array([[1, DT], [0, 1 - DT * DRAG / MASS]])
        b = np.array([[0.5 * DT * DT / MASS], [DT / MASS]])
        self.a, self.b = a, b
        n = horizon
        self.phi = np.zeros((2 * n, 2))
        self.gam = np.zeros((2 * n, n))
        ap = np.eye(2)
        for i in range(n):
            ap = a @ ap
            self.phi[2 * i:2 * i + 2] = ap
            for j in range(i + 1):
                self.gam[2 * i:2 * i + 2, j] = (np.linalg.matrix_power(a, i - j) @ b).ravel()
        wq = np.tile([math.sqrt(qp), math.sqrt(qv)], n)
        self.w = wq
        self.r = math.sqrt(r)
        self.lhs = np.vstack([wq[:, None] * self.gam, self.r * np.eye(n)])

    def __call__(self, state, ref_p, ref_v, k, pos, vel):
        force = np.zeros(2)
        for ax in range(2):
            x0 = np.array([state[ax], state[2 + ax]])
            idx = np.minimum(np.arange(k + 1, k + 1 + self.n), len(ref_p) - 1)
            ref = np.empty(2 * self.n)
            ref[0::2] = ref_p[idx, ax]
            ref[1::2] = ref_v[idx, ax]
            rhs_top = self.w * (ref - self.phi @ x0)
            rhs = np.concatenate([rhs_top, np.zeros(self.n)])
            sol = lsq_linear(self.lhs, rhs, bounds=(-FMAX, FMAX), method='bvls')
            force[ax] = sol.x[0]
        return force


def run(controller, ref_p, ref_v, steps):
    state = np.array([ref_p[0, 0], ref_p[0, 1], 0.0, 0.0])
    xs, es, fs, solve = [], [], [], []
    for k in range(steps):
        t0 = time.perf_counter()
        u = controller(state, ref_p, ref_v, k, None, None)
        solve.append(time.perf_counter() - t0)
        state = plant_step(state, u)
        xs.append(state[:2].copy())
        es.append(np.linalg.norm(state[:2] - ref_p[min(k + 1, len(ref_p) - 1)]))
        fs.append(u.copy())
    return np.array(xs), np.array(es), np.array(fs), np.array(solve)


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mil_results')
    os.makedirs(out, exist_ok=True)
    grid = build_grid()
    raw = astar(grid, START, GOAL)
    pr = prune(grid, raw)
    used, ref_xy, ds_arr = smooth_checked(grid, pr, raw)
    ds = ds_arr[1] - ds_arr[0]
    print('A* waypoints %d -> pruned %d (%.0f%% fewer); spline built from %s, clear of obstacles: %s'
          % (len(raw), len(pr), 100.0 * (1 - len(pr) / len(raw)), used, spline_clear(grid, ref_xy)))

    rows = []
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for col, v_ref in enumerate((0.8, 1.6)):
        ref_p, ref_v = make_ref(ref_xy, ds, v_ref)
        steps = len(ref_p) - 1
        res = {}
        for name, ctrl in (('PID', PID()), ('PID+FF', PIDFF()), ('MPC', MPC())):
            xs, es, fs, solve = run(ctrl, ref_p, ref_v, steps)
            res[name] = (xs, es)
            rows.append((v_ref, name, float(np.sqrt(np.mean(es ** 2))), float(es.max()),
                         float(np.sum(fs ** 2) * DT), float(solve.mean() * 1000)))
        ax = axs[0, col]
        ax.imshow(grid, origin='lower', extent=[0, N_CELLS * RES, 0, N_CELLS * RES], cmap='Greys', alpha=0.5)
        ax.plot(ref_xy[:, 0], ref_xy[:, 1], 'k--', lw=1, label='B-spline reference')
        ax.plot(res['PID'][0][:, 0], res['PID'][0][:, 1], 'tab:blue', lw=1.2, label='PID')
        ax.plot(res['PID+FF'][0][:, 0], res['PID+FF'][0][:, 1], 'tab:green', lw=1.2, label='PID+FF')
        ax.plot(res['MPC'][0][:, 0], res['MPC'][0][:, 1], 'tab:red', lw=1.2, label='MPC')
        ax.set_title('F=ma point mass, v_ref=%.1f m/s' % v_ref)
        ax.set_aspect('equal')
        ax.legend(loc='lower right', fontsize=8)
        ax2 = axs[1, col]
        tt = np.arange(len(res['PID'][1])) * DT
        ax2.plot(tt, res['PID'][1], 'tab:blue', label='PID')
        ax2.plot(tt, res['PID+FF'][1], 'tab:green', label='PID+FF')
        ax2.plot(tt, res['MPC'][1], 'tab:red', label='MPC')
        ax2.set_xlabel('time (s)')
        ax2.set_ylabel('tracking error (m)')
        ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fma_pid_vs_mpc.png'), dpi=130)

    with open(os.path.join(out, 'fma_pid_vs_mpc.csv'), 'w') as f:
        f.write('v_ref,controller,rmse_m,max_err_m,control_energy,mean_solve_ms\n')
        for r in rows:
            f.write('%.1f,%s,%.4f,%.4f,%.2f,%.3f\n' % r)
    print('v_ref  ctrl    RMSE(m)  max(m)  energy   solve(ms)')
    for r in rows:
        print('%.1f   %-6s  %.4f   %.4f   %.1f   %.3f' % r)


if __name__ == '__main__':
    main()

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tb3mil.environment.grid_map import GridMap
from tb3mil.simulation.runner import SimulationRunner
from tb3mil.simulation.metrics import compute_metrics

mp = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/turtlebot3_world_map.yaml')
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
gm = GridMap.from_nav2_map(mp, cell_size=0.1)
gm.inflate_obstacles(0.135)
free = [(x, y) for x in np.arange(-2.2, 2.3, 0.1) for y in np.arange(-1.9, 2.0, 0.1)
        if gm.is_free(*gm.world_to_cell(x, y)) and gm.clearance(x, y) > 0.2]
rng = np.random.default_rng(7)
rows = {'pid': [], 'mpc': []}
trials = 0
while trials < n:
    a, b = free[rng.integers(len(free))], free[rng.integers(len(free))]
    if np.hypot(a[0] - b[0], a[1] - b[1]) < 1.0:
        continue
    th = float(rng.uniform(-np.pi, np.pi))
    ok = True
    res = {}
    for name in ('pid', 'mpc'):
        try:
            r = SimulationRunner(gm, controller_type=name)
            r.run([a, b], theta0=th, max_time_per_leg=60.0)
            m = compute_metrics(r, robot_radius=0.105)
            res[name] = m
        except RuntimeError:
            ok = False
            break
    if not ok:
        continue
    trials += 1
    for name in res:
        rows[name].append(res[name])
print('trials', n)
print('%-6s %8s %10s %12s %12s %10s' % ('ctrl', 'success', 'mean_time', 'mean_rmse', 'min_clear', 'collisions'))
for name in ('pid', 'mpc'):
    m = rows[name]
    print('%-6s %5d/%d %9.1fs %11.3fm %11.3fm %10d' % (
        name, sum(x['all_legs_success'] for x in m), n,
        np.mean([x['total_time_s'] for x in m]), np.mean([x['rmse_ref_m'] for x in m]),
        min(x['min_clearance_m'] for x in m), sum(x['collision_steps'] for x in m)))

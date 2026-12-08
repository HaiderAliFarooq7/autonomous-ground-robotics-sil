import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tb3mil.environment.grid_map import GridMap
from tb3mil.planning.astar import AStarPlanner
from tb3mil.optimization.pruner import WaypointPruner
from tb3mil.trajectory.bspline import BSplineTrajectoryGenerator
from tb3mil.simulation.runner import SimulationRunner
from tb3mil.simulation.metrics import compute_metrics

mp = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/turtlebot3_world_map.yaml')
out = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser('~/tb3_loop/results/techniques')
os.makedirs(out, exist_ok=True)
start, goal = (-2.0, -0.5), (0.50, 0.74)

gm = GridMap.from_nav2_map(mp, cell_size=0.1)
raw_occ = gm.grid.copy()
n_occ = int(raw_occ.sum())
gm.inflate_obstacles(0.135)
n_inf = int(gm.grid.sum())
ext = gm.extent()

s = gm.snap_free(gm.world_to_cell(*start))
g = gm.snap_free(gm.world_to_cell(*goal))
astar = AStarPlanner(gm)
raw = astar.plan(s, g)
pruned = WaypointPruner(gm).prune(raw)
rw = np.array([gm.cell_to_world(*c) for c in raw])
pw = np.array([gm.cell_to_world(*c) for c in pruned])
traj = BSplineTrajectoryGenerator(degree=3).generate([tuple(p) for p in pw], 0.05)
unsafe = not all(gm.is_free(*gm.world_to_cell(x, y)) for x, y, *_ in traj)
plan0 = SimulationRunner(gm).plan(start, goal)
safe = plan0['traj']
src = plan0['smooth_source']

runner = SimulationRunner(gm, controller_type='pid')
runner.run([start, (-0.51, -0.72), goal])
m = compute_metrics(runner, robot_radius=0.105)
st = np.array(runner.log['state'])

def base(ax, title, grid):
    ax.imshow(grid.T, origin='lower', extent=ext, cmap='Greys', alpha=0.7)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=10)

fig, ax = plt.subplots(2, 3, figsize=(16, 10))
base(ax[0, 0], '1. Grid map and inflation\n%d occupied cells -> %d after inflation' % (n_occ, n_inf), gm.grid)
ax[0, 0].imshow(raw_occ.T, origin='lower', extent=ext, cmap='Greys', alpha=0.5)
base(ax[0, 1], '2. A* planner\n%d cells, %d nodes expanded' % (len(raw), astar.expanded), gm.grid)
ax[0, 1].plot(rw[:, 0], rw[:, 1], 'r.-')
base(ax[0, 2], '3. Waypoint pruning\n%d cells -> %d waypoints (%.0f%% fewer)' % (len(raw), len(pruned), 100 * (1 - len(pruned) / len(raw))), gm.grid)
ax[0, 2].plot(rw[:, 0], rw[:, 1], 'r-', lw=0.8, alpha=0.5)
ax[0, 2].plot(pw[:, 0], pw[:, 1], 'o--', color='darkorange')
base(ax[1, 0], '4. B-spline smoothing\nred dashed: pruned-only spline (%s)\ngreen: collision-checked spline from %s, %d points' % ('hits obstacles' if unsafe else 'free', src, len(safe)), gm.grid)
ax[1, 0].plot(pw[:, 0], pw[:, 1], 'o--', color='darkorange', lw=0.8)
ax[1, 0].plot(traj[:, 0], traj[:, 1], 'r--', lw=1.2)
ax[1, 0].plot(safe[:, 0], safe[:, 1], 'g-', lw=2)
base(ax[1, 1], '5. PID controller tracking\ntotal %.1f s, max cross-track %.3f m' % (m['total_time_s'], m['max_cross_track_m']), gm.grid)
for seg in runner.segments:
    t = seg['plan']['traj']
    ax[1, 1].plot(t[:, 0], t[:, 1], 'g-', lw=1)
ax[1, 1].plot(st[:, 0], st[:, 1], 'b-', lw=2)
ax[1, 2].plot(runner.log['time'], st[:, 3], label='v [m/s]')
ax[1, 2].plot(runner.log['time'], st[:, 4], label='omega [rad/s]')
ax[1, 2].set_title('PID velocity commands (limit 0.26 m/s)\nmin wall clearance %.3f m, collisions %d' % (m['min_clearance_m'], m['collision_steps']), fontsize=10)
ax[1, 2].set_xlabel('time [s]')
ax[1, 2].legend()
fig.tight_layout()
png = os.path.join(out, 'each_technique.png')
fig.savefig(png, dpi=100)
print('1 inflation : %d -> %d blocked cells' % (n_occ, n_inf))
print('2 A*        : %d cells, %d expanded' % (len(raw), astar.expanded))
print('3 pruning   : %d -> %d waypoints' % (len(raw), len(pruned)))
print('4 B-spline  : pruned-only spline collision free: %s; used %s, %d points' % (not unsafe, src, len(safe)))
print('5 PID       : %.1f s, rmse %.3f m, clearance %.3f m, collisions %d, success %s'
      % (m['total_time_s'], m['rmse_ref_m'], m['min_clearance_m'], m['collision_steps'], m['all_legs_success']))
print('figure saved:', png)

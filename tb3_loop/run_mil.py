import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from tb3mil.environment.grid_map import GridMap
from tb3mil.simulation.runner import SimulationRunner
from tb3mil.simulation.metrics import compute_metrics
from tb3mil.visualization.plots import plot_results, animate_run
from tb3mil.planning.astar import AStarPlanner
from tb3mil.planning.path_memory import PathMemory

DEFAULT_WPS = '-2.0,-0.5;-0.51,-0.72;0.50,0.74'


def parse_wps(text):
    return [tuple(float(v) for v in p.split(',')) for p in text.split(';')]


def build_map(args):
    gm = GridMap.from_nav2_map(os.path.expanduser(args.map), cell_size=args.cell)
    gm.inflate_obstacles(args.radius + args.margin)
    return gm


def benchmark(gm, wps):
    s = gm.snap_free(gm.world_to_cell(*wps[0]))
    g = gm.snap_free(gm.world_to_cell(*wps[-1]))
    astar = AStarPlanner(gm)
    t0 = time.perf_counter()
    for _ in range(5):
        pa = astar.plan(s, g)
    t_astar = (time.perf_counter() - t0) / 5
    mem = PathMemory(gm)
    t0 = time.perf_counter()
    pm = mem.retrieve(s, g)
    t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(100):
        mem.retrieve(s, g)
    t_cached = (time.perf_counter() - t0) / 100
    print('memory benchmark')
    print('  regions: %d' % len(mem.regions))
    print('  A* query          : %8.3f ms  (%d cells, %d expanded)' % (1000 * t_astar, len(pa), astar.expanded))
    print('  memory first query: %8.3f ms  (%d cells)' % (1000 * t_first, len(pm)))
    print('  memory cached     : %8.4f ms  (speedup vs A*: %.0fx)' % (1000 * t_cached, t_astar / max(t_cached, 1e-9)))


def print_table(runs):
    keys = ['total_time_s', 'distance_m', 'max_speed', 'mean_speed_moving', 'rmse_ref_m',
            'max_cross_track_m', 'mean_cross_track_m', 'min_clearance_m', 'collision_steps',
            'energy', 'all_legs_success']
    print('%-22s' % 'metric' + ''.join('%14s' % r['name'] for r in runs))
    for k in keys:
        print('%-22s' % k + ''.join('%14s' % r['metrics'][k] for r in runs))
    for r in runs:
        print('legs (%s):' % r['name'])
        for leg in r['metrics']['legs']:
            print('  ', leg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='~/turtlebot3_world_map.yaml')
    ap.add_argument('--waypoints', default=DEFAULT_WPS)
    ap.add_argument('--controller', default='pid', choices=['pid', 'mpc', 'both'])
    ap.add_argument('--planner', default='astar', choices=['astar', 'memory'])
    ap.add_argument('--cell', type=float, default=0.1)
    ap.add_argument('--radius', type=float, default=0.105)
    ap.add_argument('--margin', type=float, default=0.03)
    ap.add_argument('--theta0', type=float, default=0.0)
    ap.add_argument('--out', default=os.path.expanduser('~/tb3_loop/results/mil'))
    ap.add_argument('--gif', action='store_true')
    ap.add_argument('--benchmark', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    wps = parse_wps(args.waypoints)
    gm = build_map(args)
    print('map: %dx%d cells, cell %.3f m, inflation %.3f m' % (gm.W, gm.H, gm.cell_size, args.radius + args.margin))

    if args.benchmark:
        benchmark(gm, wps)
        return

    names = ['pid', 'mpc'] if args.controller == 'both' else [args.controller]
    runs = []
    for name in names:
        runner = SimulationRunner(gm, controller_type=name, planner_type=args.planner)
        t0 = time.perf_counter()
        runner.run(wps, theta0=args.theta0)
        wall = time.perf_counter() - t0
        metrics = compute_metrics(runner, robot_radius=args.radius)
        runs.append({'name': name, 'runner': runner, 'metrics': metrics})
        print('%s finished in %.1f s wall time' % (name, wall))

    print_table(runs)
    png = os.path.join(args.out, 'mil_result.png')
    plot_results(gm, runs, png)
    print('plot saved:', png)
    summary = {r['name']: {k: v for k, v in r['metrics'].items() if k not in ('cross_track', 'clearance')}
               for r in runs}
    with open(os.path.join(args.out, 'mil_metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    np.savez(os.path.join(args.out, 'mil_log.npz'),
             **{r['name'] + '_state': np.array(r['runner'].log['state']) for r in runs},
             **{r['name'] + '_time': np.array(r['runner'].log['time']) for r in runs})
    if args.gif:
        gif = os.path.join(args.out, 'mil_run_%s.gif' % runs[0]['name'])
        animate_run(gm, runs[0], gif)
        print('animation saved:', gif)


main()

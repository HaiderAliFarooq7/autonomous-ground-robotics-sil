import numpy as np


def compute_metrics(runner, robot_radius=0.105):
    log = runner.log
    states = np.array(log['state'])
    t = np.array(log['time'])
    v = states[:, 3]
    moving = np.abs(v) > 0.02
    pos = states[:, :2]
    dist = float(np.sum(np.hypot(np.diff(pos[:, 0]), np.diff(pos[:, 1]))))
    clearance = runner.map.clearance(pos[:, 0], pos[:, 1])
    cte = np.zeros(len(states))
    for seg in runner.segments:
        traj = seg['plan']['traj'][:, :2]
        sl = slice(seg['first'], seg['last'])
        d = np.hypot(pos[sl, 0][:, None] - traj[None, :, 0], pos[sl, 1][:, None] - traj[None, :, 1])
        cte[sl] = d.min(axis=1)
    legs = []
    for seg in runner.segments:
        p = seg['plan']
        legs.append({
            'leg': seg['leg'],
            'success': seg['success'],
            'time_s': round(seg['time'], 2),
            'goal_error_m': round(seg['goal_error'], 3),
            'raw_cells': len(p['raw']),
            'pruned_waypoints': len(p['pruned']),
            'reduction_pct': round(100.0 * (1 - len(p['pruned']) / max(1, len(p['raw']))), 1),
            'smooth_source': p['smooth_source'],
            'smooth_collision_free': p['smooth_ok'],
            't_plan_ms': round(1000 * p['t_plan'], 2),
            't_prune_ms': round(1000 * p['t_prune'], 2),
            't_spline_ms': round(1000 * p['t_spline'], 2),
        })
    return {
        'controller': runner.controller_type,
        'total_time_s': round(float(t[-1] + runner.dt), 2),
        'distance_m': round(dist, 2),
        'max_speed': round(float(np.max(np.abs(v))), 3),
        'mean_speed_moving': round(float(np.mean(np.abs(v[moving]))) if moving.any() else 0.0, 3),
        'rmse_ref_m': round(runner.compute_rmse(), 3),
        'max_cross_track_m': round(float(cte.max()), 3),
        'mean_cross_track_m': round(float(cte.mean()), 3),
        'min_clearance_m': round(float(clearance.min()), 3),
        'collision_steps': int(np.sum(clearance < robot_radius)),
        'energy': round(float(np.sum(np.sum(np.array(log['control']) ** 2, axis=1)) * runner.dt), 2),
        'all_legs_success': all(s['success'] for s in runner.segments),
        'legs': legs,
        'cross_track': cte,
        'clearance': clearance,
    }

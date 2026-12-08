import time
import numpy as np
from tb3mil.planning.astar import AStarPlanner
from tb3mil.planning.path_memory import PathMemory
from tb3mil.optimization.pruner import WaypointPruner
from tb3mil.trajectory.bspline import BSplineTrajectoryGenerator
from tb3mil.dynamics.robot_model import DifferentialDriveRobot
from tb3mil.control.pid_controller import PIDController
from tb3mil.control.mpc_controller import MPCController


class SimulationRunner:
    def __init__(self, grid_map, controller_type='pid', planner_type='astar', dt=0.05,
                 reach_tol=0.15, final_tol=0.06, goal_tol=0.25, v_max=0.26, w_max=1.82):
        self.map = grid_map
        self.dt = dt
        self.controller_type = controller_type
        self.reach_tol = reach_tol
        self.final_tol = final_tol
        self.goal_tol = goal_tol
        self.planner = AStarPlanner(grid_map)
        self.memory = PathMemory(grid_map) if planner_type == 'memory' else None
        self.pruner = WaypointPruner(grid_map)
        self.traj_gen = BSplineTrajectoryGenerator(degree=3)
        self.robot = DifferentialDriveRobot(dt=dt, v_max=v_max, w_max=w_max)
        if controller_type == 'pid':
            self.controller = PIDController(kp_v=2.0, ki_v=0.05, kd_v=0.05,
                                            kp_w=3.0, ki_w=0.1, kd_w=0.1,
                                            dt=dt, v_max=v_max, w_max=w_max)
        else:
            self.controller = MPCController(v_max=v_max, w_max=w_max, dt=dt)
        self.log = {'time': [], 'state': [], 'ref': [], 'control': [], 'leg': []}
        self.segments = []

    def _end_xy(self, cell, original_cell, xy):
        if cell == original_cell:
            return xy
        return self.map.cell_to_world(*cell)

    def _traj_free(self, traj):
        for x, y, _ in traj:
            c = self.map.world_to_cell(x, y)
            if not self.map.is_free(*c):
                return False
        return True

    def _smooth(self, raw, pruned, start_xy, goal_xy, start_cell, goal_cell, s0, g0):
        def to_world(cells):
            pts = [self.map.cell_to_world(*c) for c in cells]
            pts[0] = self._end_xy(start_cell, s0, start_xy)
            pts[-1] = self._end_xy(goal_cell, g0, goal_xy)
            return pts

        candidates = [('pruned', pruned)]
        for step in (8, 4, 2, 1):
            sub = list(raw[::step])
            if sub[-1] != raw[-1]:
                sub.append(raw[-1])
            candidates.append(('raw/%d' % step, sub))
        traj, label = None, None
        for label, cells in candidates:
            traj = self.traj_gen.generate(to_world(cells), self.dt)
            if self._traj_free(traj):
                return traj, label, True
        return traj, label, False

    def plan(self, start_xy, goal_xy):
        s0 = self.map.world_to_cell(*start_xy)
        g0 = self.map.world_to_cell(*goal_xy)
        s = self.map.snap_free(s0)
        g = self.map.snap_free(g0)
        if s is None or g is None:
            raise RuntimeError('start or goal is not near free space')
        t0 = time.perf_counter()
        raw = self.memory.retrieve(s, g) if self.memory else self.planner.plan(s, g)
        t1 = time.perf_counter()
        if raw is None:
            raise RuntimeError('planner found no path')
        pruned = self.pruner.prune(raw)
        t2 = time.perf_counter()
        traj, label, ok = self._smooth(raw, pruned, start_xy, goal_xy, s, g, s0, g0)
        t3 = time.perf_counter()
        return {'raw': raw, 'pruned': pruned, 'traj': traj, 'smooth_source': label,
                'smooth_ok': ok, 't_plan': t1 - t0, 't_prune': t2 - t1, 't_spline': t3 - t2}

    def run(self, waypoints, theta0=0.0, max_time_per_leg=90.0):
        x0, y0 = waypoints[0]
        state = np.array([x0, y0, theta0, 0.0, 0.0])
        t_global = 0.0
        for leg in range(len(waypoints) - 1):
            goal = waypoints[leg + 1]
            plan = self.plan((state[0], state[1]), goal)
            self.controller.reset()
            traj = plan['traj']
            ref_idx = 0
            t_leg = 0.0
            first = len(self.log['time'])
            while t_leg < max_time_per_leg and ref_idx < len(traj):
                ref = traj[ref_idx]
                if self.controller_type == 'mpc':
                    ctrl = self.controller.compute(state, traj[ref_idx:ref_idx + 120])
                else:
                    ctrl = self.controller.compute(state, ref)
                state = self.robot.step(state, ctrl)
                self.log['time'].append(t_global)
                self.log['state'].append(state.copy())
                self.log['ref'].append(np.array(ref).copy())
                self.log['control'].append(np.array(ctrl).copy())
                self.log['leg'].append(leg)
                while ref_idx < len(traj):
                    tol = self.final_tol if ref_idx == len(traj) - 1 else self.reach_tol
                    if np.hypot(state[0] - traj[ref_idx][0], state[1] - traj[ref_idx][1]) >= tol:
                        break
                    ref_idx += 1
                t_leg += self.dt
                t_global += self.dt
            dist_goal = float(np.hypot(state[0] - goal[0], state[1] - goal[1]))
            self.segments.append({'leg': leg, 'start': tuple(waypoints[leg]), 'goal': tuple(goal),
                                  'plan': plan, 'time': t_leg, 'goal_error': dist_goal,
                                  'success': bool(ref_idx >= len(traj) and dist_goal <= self.goal_tol),
                                  'first': first, 'last': len(self.log['time'])})
        return self.log

    def compute_rmse(self):
        states = np.array(self.log['state'])
        refs = np.array(self.log['ref'])
        errors = np.hypot(states[:, 0] - refs[:, 0], states[:, 1] - refs[:, 1])
        return float(np.sqrt(np.mean(errors ** 2)))

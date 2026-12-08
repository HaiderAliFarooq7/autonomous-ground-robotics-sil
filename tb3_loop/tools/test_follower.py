import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tb3mil.environment.grid_map import GridMap
from tb3mil.simulation.runner import SimulationRunner
from tb3mil.control.path_follower import PathFollower
from tb3mil.dynamics.robot_model import DifferentialDriveRobot

mp = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/turtlebot3_world_map.yaml')
gm = GridMap.from_nav2_map(mp, cell_size=0.1)
gm.inflate_obstacles(0.135)
runner = SimulationRunner(gm)
wps = [(-2.0, -0.5), (-0.51, -0.72), (0.50, 0.74)]
robot = DifferentialDriveRobot()
state = np.array([wps[0][0], wps[0][1], 0.0, 0.0, 0.0])
mode = sys.argv[2] if len(sys.argv) > 2 else "pid"
follower = PathFollower(mode=mode)
total = 0.0
for goal in wps[1:]:
    plan = runner.plan((state[0], state[1]), goal)
    follower.set_path(plan['traj'])
    t = 0.0
    while True:
        v, w, status = follower.step(state[0], state[1], state[2])
        if status != 'running':
            break
        state = robot.step(state, np.array([v, w]))
        t += 0.05
    err = float(np.hypot(state[0] - goal[0], state[1] - goal[1]))
    print('leg to', goal, 'status', status, 'time %.2f s' % t, 'error %.3f m' % err)
    total += t
print('total %.2f s' % total)

#!/usr/bin/env python3
"""actuator check in free fall: hold the stand pose, drop the robot from 3 m, step the joint targets, log the joint response"""
import rclpy, time, subprocess, json, numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from rosgraph_msgs.msg import Clock
J = [l + '_' + j + '_joint' for l in ('fl', 'fr', 'hl', 'hr') for j in ('hipx', 'hipy', 'knee')]
import sys
A = np.array([0, -0.773, 1.50] * 4)
B = np.array([float(v) for v in sys.argv[1].split(',')] * 4) if len(sys.argv) > 1 else np.array([0.15, -0.45, 1.85] * 4)
rclpy.init(); n = Node('stepresp')
pub = {j: n.create_publisher(Float64, '/m20/jcmd/' + j, 10) for j in J}
S = {'t': None, 'log': []}
n.create_subscription(Clock, '/clock', lambda m: S.__setitem__('t', m.clock.sec + m.clock.nanosec * 1e-9), 50)
def js(m):
    if S['t'] is None: return
    idx = {nm: i for i, nm in enumerate(m.name)}
    if all(j in idx for j in J):
        S['log'].append([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9] + [m.position[idx[j]] for j in J])
n.create_subscription(JointState, '/joint_states', js, 50)
def send(q):
    for i, j in enumerate(J): pub[j].publish(Float64(data=float(q[i])))
t0 = time.time()
while time.time() - t0 < 2.0: send(A); rclpy.spin_once(n, timeout_sec=0.02)
subprocess.run(['gz', 'service', '-s', '/world/fyp_world/set_pose', '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean', '--timeout', '3000',
                '--req', 'name: "lite3", position: {x: -6.2, y: 1.5, z: 4.0}, orientation: {w: 1}'], capture_output=True)
ts = S['t']; S['log'] = []
while S['t'] is None or S['t'] - ts < 0.15: send(A); rclpy.spin_once(n, timeout_sec=0.005)
tstep = S['t']
while S['t'] - ts < 0.75: send(B); rclpy.spin_once(n, timeout_sec=0.005)
L = np.array(S['log']); L[:, 0] -= tstep
out = {'tstep': 0.0, 'log': L[::2].round(4).tolist()}
json.dump(out, open('/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP/remote/stepresp.json', 'w'))
print('target', B[:3]); print('final (sim t %.2f)' % L[-1, 0]); print(np.round(L[-1, 1:13].reshape(4, 3), 3))

#!/usr/bin/env python3
"""hold a fixed joint pose with no policy running, print the settled joint angles, body height and gravity vector"""
import rclpy, time, sys, numpy as np, math
from rclpy.node import Node
from sensor_msgs.msg import JointState, Imu
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64
J = [l + '_' + j + '_joint' for l in ('fl', 'fr', 'hl', 'hr') for j in ('hipx', 'hipy', 'knee')]
L1, L2, h = 0.2, 0.21, float(sys.argv[1]) if len(sys.argv) > 1 else 0.30
th = -math.acos((L1 * L1 + h * h - L2 * L2) / (2 * h * L1)); kn = math.pi - math.acos((L1 * L1 + L2 * L2 - h * h) / (2 * L1 * L2))
A = np.array([0, th, kn] * 4)
rclpy.init(); n = Node('holdpose')
pub = {j: n.create_publisher(Float64, '/m20/jcmd/' + j, 10) for j in J}
S = {}
def js(m):
    idx = {nm: i for i, nm in enumerate(m.name)}
    if all(j in idx for j in J): S['q'] = np.array([m.position[idx[j]] for j in J])
n.create_subscription(JointState, '/joint_states', js, 10)
n.create_subscription(Odometry, '/odom', lambda m: S.__setitem__('z', m.pose.pose.position.z), 10)
def imu(m):
    q = m.orientation; x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    S['g'] = R.T @ np.array([0, 0, -1.0])
n.create_subscription(Imu, '/m20/imu', imu, 10)
import subprocess
def hold(T):
    t0 = time.time()
    while time.time() - t0 < T:
        for i, j in enumerate(J): pub[j].publish(Float64(data=float(A[i])))
        rclpy.spin_once(n, timeout_sec=0.02)
hold(4)
if len(sys.argv) > 2:
    subprocess.run(['gz', 'service', '-s', '/world/fyp_world/set_pose', '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean', '--timeout', '3000',
                    '--req', 'name: "lite3", position: {x: %s, y: %s, z: 0.36}, orientation: {w: 1}' % tuple(sys.argv[2].split(','))], capture_output=True)
hold(5)
print('target', np.round(A, 4).tolist())
print('q', np.round(S['q'], 4).tolist()); print('z', round(S['z'], 4), 'g', np.round(S['g'], 4).tolist())

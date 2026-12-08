#!/usr/bin/env python3
"""open-loop speed calibration of the walking policy: commands each speed for a fixed SIMULATED time and measures the
steady part (last window) from /odom. usage: cal.py [cmd_topic]"""
import rclpy, math, numpy as np, sys
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
rclpy.init(); n = Node('cal'); M = {'h': [], 'j': []}
def od(m):
    q = m.pose.pose.orientation; p = m.pose.pose.position
    st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    M['h'].append((st, p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), p.z, m.twist.twist.angular.x, m.twist.twist.angular.y)); M['h'] = M['h'][-1500:]
n.create_subscription(Odometry, '/odom', od, 50)
n.create_subscription(JointState, '/joint_states', lambda m: (M['j'].append(m.velocity[:12] if m.velocity else [0]), M.__setitem__('j', M['j'][-400:])), 50)
pub = n.create_publisher(Twist, sys.argv[1] if len(sys.argv) > 1 else '/cmd_vel_guarded', 10)
while not M['h']: rclpy.spin_once(n, timeout_sec=0.05)
def simt(): return M['h'][-1][0]
def rate(win):
    h = M['h']; t1 = h[-1][0]; a = [x for x in h if x[0] >= t1 - win]; s, e = a[0], a[-1]; dt = max(e[0] - s[0], 1e-3)
    dyaw = np.unwrap([x[3] for x in a]); c, sn = math.cos(s[3]), math.sin(s[3]); dx, dy = e[1] - s[1], e[2] - s[2]
    z = np.array([x[4] for x in a]); br = np.sqrt(np.mean(np.array([x[5:] for x in a]) ** 2)); lv = np.sqrt(np.mean(np.array(M['j'][-100:]) ** 2))
    return np.array([(c * dx + sn * dy) / dt, (-sn * dx + c * dy) / dt, (dyaw[-1] - dyaw[0]) / dt]), z.mean(), br, lv
def run(vx, vy, wz, T, win=1.5):
    tw = Twist(); tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz); t0 = simt()
    while simt() - t0 < T: pub.publish(tw); rclpy.spin_once(n, timeout_sec=0.01)
    return rate(win)
r, z, br, lv = run(0, 0, 0, 3, 2.5); print('IDLE drift %s z %.3f body-rate %.3f leg-vel %.2f' % (np.round(r, 3), z, br, lv), flush=True)
WZ = [float(v) for v in (sys.argv[2].split(',') if len(sys.argv) > 2 else '0.2,0.4,0.7'.split(','))]
VX = [float(v) for v in (sys.argv[3].split(',') if len(sys.argv) > 3 else '0.2,0.4,0.7'.split(','))]
VY = [float(v) for v in (sys.argv[4].split(',') if len(sys.argv) > 4 else '0.2,0.5'.split(','))]
for wz in WZ:
    r, z, br, lv = run(0, 0, wz, 4, 2.0); run(0, 0, 0, 1.5); print('YAW %.2f -> %.2f  z %.3f body-rate %.3f leg-vel %.2f' % (wz, r[2], z, br, lv), flush=True)
for vx in VX:
    r, z, br, lv = run(vx, 0, 0, 4, 2.0); run(0, 0, 0, 1.5); b, _, _, _ = run(-vx, 0, 0, 4, 2.0); run(0, 0, 0, 1.5)
    print('VX %.2f -> %.2f (back %.2f)  z %.3f body-rate %.3f leg-vel %.2f' % (vx, r[0], b[0], z, br, lv), flush=True)
for vy in VY:
    r, z, br, lv = run(0, vy, 0, 4, 2.0); run(0, 0, 0, 1.5); b, _, _, _ = run(0, -vy, 0, 4, 2.0); run(0, 0, 0, 1.5); print('VY %.2f -> %.2f (back %.2f)' % (vy, r[1], b[1]), flush=True)

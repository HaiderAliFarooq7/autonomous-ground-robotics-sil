#!/usr/bin/env python3
"""send operator commands to the brain one after another and log progress in simulated time.
usage: navtest.py "go to the south-west corner" "go to the doorway" ...   (each waits until the robot is idle again, max 240 s sim)"""
import rclpy, time, json, sys, math, numpy as np
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String
rclpy.init(); n = Node('navtest'); M = {'o': [], 'c': [], 'ev': []}
def od(m):
    M['t'] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9; M['p'] = m.pose.pose.position
    M['o'].append((m.twist.twist.linear.x, m.twist.twist.angular.z, m.pose.pose.position.z))
n.create_subscription(Odometry, '/odom', od, 50)
n.create_subscription(Twist, '/cmd_vel_safe', lambda m: M['c'].append((m.linear.x, m.angular.z)), 50)
n.create_subscription(String, '/m20/state', lambda m: M.__setitem__('s', json.loads(m.data)), 10)
n.create_subscription(String, '/m20/event', lambda m: M['ev'].append(m.data), 10)
n.create_subscription(String, '/m20/say', lambda m: M['ev'].append('SAY ' + m.data), 10)
pub = n.create_publisher(String, '/m20/command', 10)
w0 = time.time()
while 't' not in M or 's' not in M:
    rclpy.spin_once(n, timeout_sec=0.05)
    if time.time() - w0 > 30: print('no /odom or /m20/state'); sys.exit(1)
for cmd in sys.argv[1:]:
    print('>>> %s   (start %.1f, %.1f)' % (cmd, M['p'].x, M['p'].y), flush=True)
    w = time.time()
    while pub.get_subscription_count() == 0 and time.time() - w < 10: rclpy.spin_once(n, timeout_sec=0.1)
    time.sleep(0.5); pub.publish(String(data=cmd))
    while time.time() - w < 1.0: rclpy.spin_once(n, timeout_sec=0.02)
    t0 = M['t']; last = t0; dist = 0.0; prev = (M['p'].x, M['p'].y); busy = False
    while M['t'] - t0 < 240:
        rclpy.spin_once(n, timeout_sec=0.02)
        p = (M['p'].x, M['p'].y); dist += math.hypot(p[0] - prev[0], p[1] - prev[1]); prev = p
        mode = M.get('s', {}).get('mode')
        busy = busy or mode not in (None, 'idle')
        if M['t'] - last >= 5:
            last = M['t']; o = np.array(M['o'] or [[0, 0, 0]]); c = np.array(M['c'] or [[0, 0]])
            print('  %5.1fs %-10s at (%.2f, %.2f) cmd vx %.2f wz %+.2f | meas vx %.2f wz %+.2f z %.3f%s' % (M['t'] - t0, mode, p[0], p[1], c[:, 0].mean(), c[:, 1].mean(), o[:, 0].mean(), o[:, 1].mean(), o[:, 2].mean(),
                  ('  | ' + ' / '.join(M['ev'][-3:])) if M['ev'] else ''), flush=True)
            M['o'].clear(); M['c'].clear(); M['ev'].clear()
        if busy and mode == 'idle' and M['t'] - t0 > 3: break
        if not busy and M['t'] - t0 > 15: break
    print('  done in %.1f s sim, %.2f m walked, end (%.2f, %.2f), wall %.0f s' % (M['t'] - t0, dist, M['p'].x, M['p'].y, time.time() - w), flush=True)

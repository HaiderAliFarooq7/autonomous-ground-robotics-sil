#!/usr/bin/env python3
"""drop the robot from 4 m and fit the fall: checks the gravity / external force on the body"""
import rclpy, time, subprocess, numpy as np
from rclpy.node import Node
from nav_msgs.msg import Odometry
rclpy.init(); n = Node('droptest'); Z = []
n.create_subscription(Odometry, '/odom', lambda m: Z.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.pose.pose.position.z)), 50)
t0 = time.time()
while time.time() - t0 < 1: rclpy.spin_once(n, timeout_sec=0.01)
subprocess.run(['gz', 'service', '-s', '/world/fyp_world/set_pose', '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean', '--timeout', '3000',
                '--req', 'name: "lite3", position: {x: -4.4, y: 1.2, z: 4.0}, orientation: {w: 1}'], capture_output=True)
Z.clear(); t0 = time.time()
while time.time() - t0 < 1.2: rclpy.spin_once(n, timeout_sec=0.01)
a = np.array(Z); a = a[a[:, 1] > 1.0]; a = a[a[:, 1] < 3.95]
c = np.polyfit(a[:, 0] - a[0, 0], a[:, 1], 2)
print('samples', len(a), 'fitted g = %.3f m/s^2' % (-2 * c[0]))

#!/usr/bin/env python3
"""lie down, then send a go-to while lying: print posture_state / brain mode over time"""
import rclpy, time, json
from rclpy.node import Node
from std_msgs.msg import String
rclpy.init(); n = Node('posturetest'); M = {}
n.create_subscription(String, '/m20/posture_state', lambda m: M.__setitem__('p', m.data), 10)
n.create_subscription(String, '/m20/state', lambda m: M.__setitem__('s', json.loads(m.data)), 10)
pub = n.create_publisher(String, '/m20/command', 10)
def spin(T):
    t = time.time()
    while time.time() - t < T: rclpy.spin_once(n, timeout_sec=0.05)
spin(3); pub.publish(String(data='lie down')); spin(15)
print('after lie down:', M.get('p'), M.get('s', {}).get('mode'))
pub.publish(String(data='go to the gate'))
for k in range(16):
    spin(2); print('%2ds posture %-40s mode %s busy %s' % (2 * k + 2, M.get('p'), M.get('s', {}).get('mode'), M.get('s', {}).get('busy')), flush=True)

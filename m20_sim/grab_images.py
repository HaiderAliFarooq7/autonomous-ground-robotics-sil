#!/usr/bin/env python3
import os
import sys

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sil_integration'))
import ros_img

out = sys.argv[1]
topics = sys.argv[2:]
rclpy.init()
n = Node('grab')
got = {}
for t in topics:
    n.create_subscription(Image, t, lambda m, t=t: got.setdefault(t, m), qos_profile_sensor_data)
import time
t0 = time.time()
while time.time() - t0 < 20 and len(got) < len(topics):
    rclpy.spin_once(n, timeout_sec=0.2)
for t, m in got.items():
    cv2.imwrite(os.path.join(out, t.strip('/').replace('/', '_') + '.jpg'), ros_img.to_bgr(m))
print('grabbed', sorted(got), 'missing', sorted(set(topics) - set(got)))

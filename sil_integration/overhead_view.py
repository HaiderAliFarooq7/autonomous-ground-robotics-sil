#!/usr/bin/env python3
"""External (overhead) camera view for the M20 simulation.
 in : /surveillance_camera/image_raw, /odom, /person/odom, /plan
 out: /vision/annotated/compressed  (YOLO person boxes + robot, planned path and person markers projected into the picture)"""
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'm20_sim'))
import ros_img
import terrain as T

CAM = dict(x=0.0, y=-9.0, z=17.0, pitch=1.08, hfov=1.25)


class View(Node):
    def __init__(self):
        super().__init__('overhead_view')
        self.declare_parameter('device', 'cpu', ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter('detect_hz', 0.5)
        dev = str(self.get_parameter('device').value)
        self.device = int(dev) if dev.isdigit() else dev
        self.yolo = None
        try:
            from ultralytics import YOLO
            self.yolo = YOLO('yolov8n.pt')
        except Exception as e:
            self.get_logger().warn('YOLO unavailable (%s): markers only' % e)
        self.img = None
        self.dets = []
        self.robot = None
        self.person = None
        self.plan = []
        self.last_det = 0.0
        self.create_subscription(Image, '/surveillance_camera/image_raw', self.on_img, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'robot', (m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z)), 10)
        self.create_subscription(Odometry, '/person/odom', lambda m: setattr(self, 'person', (m.pose.pose.position.x, m.pose.pose.position.y)), 10)
        self.create_subscription(Path, '/plan', lambda m: setattr(self, 'plan', [(p.pose.position.x, p.pose.position.y) for p in m.poses][::4]), 10)
        from sensor_msgs.msg import CompressedImage
        self.pub = self.create_publisher(CompressedImage, '/vision/annotated/compressed', 5)
        self.create_timer(0.25, self.tick)

    def on_img(self, m):
        self.img = m

    def proj(self, x, y, z, W, H):
        c = CAM
        p, f = c['pitch'], (W / 2.0) / math.tan(c['hfov'] / 2.0)
        d = np.array([x - c['x'], y - c['y'], z - c['z']])
        fw = np.array([0.0, math.cos(p), -math.sin(p)])
        rt = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, math.sin(p), math.cos(p)])
        k = d @ fw
        if k < 0.1:
            return None
        return int(W / 2.0 + f * (d @ rt) / k), int(H / 2.0 - f * (d @ up) / k)

    def tick(self):
        if self.img is None:
            return
        m = self.img
        fr = ros_img.to_bgr(m).copy()
        H, W = fr.shape[:2]
        s = W / 1280.0
        now = time.time()
        if self.yolo is not None and now - self.last_det > 1.0 / float(self.get_parameter('detect_hz').value):
            self.last_det = now
            r = self.yolo.predict(fr, classes=[0], conf=0.2, imgsz=960, verbose=False, device=self.device)[0]
            self.dets = [[float(v) for v in b.xyxy[0].tolist()] + [float(b.conf[0])] for b in r.boxes]
        for x1, y1, x2, y2, cf in self.dets:
            cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), max(2, int(2 * s)))
            cv2.putText(fr, 'person %.2f' % cf, (int(x1), max(14, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 255, 0), 2)
        if len(self.plan) > 1:
            pts = [self.proj(x, y, T.height(x, y) + 0.02, W, H) for x, y in self.plan]
            pts = np.array([p for p in pts if p], np.int32)
            if len(pts) > 1:
                cv2.polylines(fr, [pts], False, (0, 200, 255), max(2, int(3 * s)))
        rb = self.robot
        if rb:
            q = self.proj(rb[0], rb[1], T.height(rb[0], rb[1]) + 0.3, W, H)
            if q:
                cv2.circle(fr, q, int(16 * s), (255, 200, 0), max(2, int(3 * s)))
                cv2.putText(fr, os.environ.get('ROBOT', 'lite3').upper().replace('LITE3', 'Lite3'), (q[0] + int(18 * s), q[1] - int(8 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 200, 0), 2)
        if self.person:
            px, py = self.person
            q = self.proj(px, py, T.height(px, py) + 0.9, W, H)
            if q:
                dist = math.hypot(px - rb[0], py - rb[1]) if rb else 99.0
                col = (0, 0, 255) if dist < 1.2 else ((0, 140, 255) if dist < 2.5 else (0, 200, 0))
                cv2.circle(fr, q, int(18 * s), col, max(2, int(3 * s)))
                cv2.putText(fr, 'human %.1f m' % dist, (q[0] + int(20 * s), q[1] + int(5 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, col, 2)
        self.pub.publish(ros_img.bgr_to_compressed(fr, self.get_clock().now().to_msg()))


def main():
    rclpy.init()
    n = View()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

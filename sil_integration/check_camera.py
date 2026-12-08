#!/usr/bin/env python3
import os
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sil_logic as sl

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/camera_check.png')
import fyp_cfg as cfg
A = cfg.ARENA
PILLARS = [(A['x0'], A['y0']), (A['x1'], A['y0']), (A['x0'], A['y1']), (A['x1'], A['y1'])] + [(b[0], b[1]) for b in cfg.BOXES] + [(c[0], c[1]) for c in cfg.CYLS]
MARKS = [('stay', cfg.STAY_POINT, (0, 0, 255)), ('robot', cfg.ROBOT_START[:2], (255, 0, 0))]
for n, v in cfg.PEOPLE.items():
    for k, s in enumerate(v['stops']):
        MARKS.append((n[7:] + str(k), s[:2], (0, 200, 0)))


class Check(Node):
    def __init__(self):
        super().__init__('check_camera')
        self.create_subscription(Image, '/surveillance_camera/image_raw', self.cb, qos_profile_sensor_data)
        self.n = 0

    def cb(self, m):
        self.n += 1
        if self.n < 15:
            return
        raw = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        img = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if m.encoding == 'rgb8' else raw.copy()
        for p in PILLARS:
            q = sl.project_world_point((p[0], p[1], 0.0))
            if q:
                cv2.circle(img, (int(q[0]), int(q[1])), 4, (255, 0, 255), 1)
        for name, p, col in MARKS:
            q = sl.project_world_point((p[0], p[1], 0.0))
            if q:
                cv2.circle(img, (int(q[0]), int(q[1])), 6, col, 2)
                cv2.putText(img, name, (int(q[0]) + 8, int(q[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        cv2.imwrite(OUT, img)
        print('saved', OUT, img.shape)
        raise SystemExit


def main():
    rclpy.init()
    try:
        rclpy.spin(Check())
    except SystemExit:
        pass


if __name__ == '__main__':
    main()

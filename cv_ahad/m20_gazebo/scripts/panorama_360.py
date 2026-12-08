#!/usr/bin/env python3
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO
import torch
import cv2
import numpy as np
import math
import time
from collections import deque

ORDER = ['left', 'front', 'right', 'back']
TOPICS = {
    'front': '/camera/image_raw',
    'right': '/camera_right/image_raw',
    'back': '/camera_back/image_raw',
    'left': '/camera_left/image_raw',
}
W = 640


class Panorama360(Node):
    def __init__(self):
        super().__init__('panorama_360')
        torch.set_num_threads(3)
        self.bridge = CvBridge()
        self.models = {k: YOLO('yolov8n.pt') for k in ORDER}
        self.frames = {k: None for k in ORDER}
        self.tracks = {k: {} for k in ORDER}
        self.roads = {k: [] for k in ORDER}
        self.turn = 0
        self.h_fov = 1.396
        self.DEPTH_CONST = 1200.0
        self.STATIC_T = 0.05
        self.RUNNING_T = 0.6
        self.kernel = np.ones((7, 7), np.uint8)
        for k in ORDER:
            self.create_subscription(Image, TOPICS[k], self.make_cb(k), 1)
        self.create_timer(0.25, self.tick)
        cv2.namedWindow('360 Panorama Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('360 Panorama Detection', 1600, 400)
        self.get_logger().info('round-robin 360 detection started...')

    def make_cb(self, k):
        def cb(msg):
            self.frames[k] = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        return cb

    def classify(self, speed):
        if speed < self.STATIC_T:
            return 'STATIC'
        if speed < self.RUNNING_T:
            return 'WALKING'
        return 'RUNNING'

    def overlaps(self, box, others):
        x1, y1, x2, y2 = box
        a = (x2 - x1) * (y2 - y1)
        if a <= 0:
            return False
        for o in others:
            ix = max(0, min(x2, o[2]) - max(x1, o[0]))
            iy = max(0, min(y2, o[3]) - max(y1, o[1]))
            if ix * iy / a > 0.2:
                return True
        return False

    def find_road(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 45), (180, 45, 150))
        mask[:250, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            if cv2.contourArea(c) >= 3000:
                polys.append(cv2.approxPolyDP(c, 8, True))
        return polys

    def infer(self, k):
        frame = self.frames[k].copy()
        now = time.time()
        model = self.models[k]
        res = model.track(frame, persist=True, tracker='bytetrack.yaml', imgsz=1280, conf=0.25, iou=0.7, verbose=False, device=os.environ.get('YOLO_DEVICE', 'cpu'))[0]
        self.roads[k] = self.find_road(frame)
        tr = self.tracks[k]
        seen = {}
        if res.boxes.id is not None:
            ids = res.boxes.id.tolist()
            boxes = res.boxes.xyxy.tolist()
            clss = res.boxes.cls.tolist()
            confs = res.boxes.conf.tolist()
            for i in range(len(ids)):
                tid = int(ids[i])
                x1, y1, x2, y2 = boxes[i]
                t = tr.get(tid)
                if t is None:
                    t = {'hist': deque(maxlen=6), 'state': 'STATIC', 'speed': 0.0, 'dir': 0.0}
                    tr[tid] = t
                cx = (x1 + x2) / 2
                bh = y2 - y1
                pan = ((cx - W / 2) / (W / 2)) * (self.h_fov / 2)
                depth = self.DEPTH_CONST / bh if bh > 0 else 10.0
                lat = depth * math.tan(pan)
                t['hist'].append((now, lat, depth))
                if len(t['hist']) >= 2:
                    t0, l0, d0 = t['hist'][0]
                    t1, l1, d1 = t['hist'][-1]
                    dt = t1 - t0
                    if dt > 0:
                        sp = math.hypot(l1 - l0, d1 - d0) / dt
                        t['speed'] = sp
                        t['state'] = self.classify(sp)
                        t['dir'] = math.degrees(math.atan2(l1 - l0, d1 - d0)) % 360 if sp > self.STATIC_T else 0.0
                t['box'] = boxes[i]
                t['label'] = model.names[int(clss[i])]
                t['conf'] = confs[i]
                t['seen'] = now
                t['ghost'] = False
                seen[tid] = boxes[i]
        for tid, t in seen.items():
            others = [b for j, b in seen.items() if j != tid]
            tr[tid]['occl'] = self.overlaps(tr[tid]['box'], others)
        for tid in list(tr.keys()):
            if tid in seen:
                continue
            t = tr[tid]
            hold = 6.0 if t.get('occl') else 1.5
            if now - t['seen'] > hold:
                del tr[tid]
            else:
                t['ghost'] = True

    def tick(self):
        if any(self.frames[k] is None for k in ORDER):
            return
        k = ORDER[self.turn % 4]
        self.turn += 1
        self.infer(k)
        tiles = []
        for name in ORDER:
            img = self.frames[name].copy()
            for poly in self.roads[name]:
                cv2.polylines(img, [poly], True, (255, 0, 255), 3)
                p = poly[0][0]
                cv2.putText(img, 'ROAD/PATH', (int(p[0]), int(p[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            for tid, t in self.tracks[name].items():
                if 'box' not in t:
                    continue
                x1, y1, x2, y2 = [int(v) for v in t['box']]
                color = (0, 140, 255) if t['ghost'] else (255, 0, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                head = name[0].upper() + str(tid) + ' ' + t['label'] + ' ' + format(t['conf'], '.2f')
                if t['ghost']:
                    head += ' OCCLUDED'
                cv2.putText(img, head, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                info = t['state'] + ' ' + format(t['speed'], '.2f') + 'm/s dir=' + format(t['dir'], '.0f')
                cv2.putText(img, info, (x1, min(470, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 200), 1)
            tiles.append(img)
        cv2.imshow('360 Panorama Detection', np.hstack(tiles))
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = Panorama360()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

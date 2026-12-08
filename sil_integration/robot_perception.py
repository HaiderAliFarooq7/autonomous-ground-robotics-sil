#!/usr/bin/env python3
"""Robot-side perception: one virtual 360 camera + pseudo-thermal + person detection/range ('radar').
Subscribes the four ring cameras, publishes:
  /camera360/image_raw            equirectangular panorama (rgb8)
  /camera360/annotated/compressed panorama with person boxes, bearing and range
  /thermal/image_raw              false-colour thermal view (rgb8)
  /fyp/detections_360             JSON list [{id?,conf,bearing_deg,range_m,bbox}]
  /radar/target_range             Float32, nearest person range in metres (-1 if none)
  /robot/detections (vision_msgs/Detection2DArray) when vision_msgs is installed
"""
import json
import os
import sys

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float32, String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fyp_cfg as cfg
import pano_logic as pl
import ros_img

try:
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
    HAVE_VM = True
except Exception:
    HAVE_VM = False


class RobotPerception(Node):
    def __init__(self):
        super().__init__('robot_perception')
        self.declare_parameter('device', 'cpu', ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter('model', 'yolov8n.pt')
        self.declare_parameter('detect_hz', 2.0)
        self.declare_parameter('conf', 0.3)
        dev = str(self.get_parameter('device').value)
        self.device = int(dev) if dev.isdigit() else dev
        self.conf = float(self.get_parameter('conf').value)
        self.st = pl.Stitcher(cfg.PANO_W, cfg.PANO_H, cfg.PANO_LAT, cfg.RING_W, cfg.RING_H, cfg.CAM_HFOV)
        self.imgs = {}
        for name, _ in pl.CAMS:
            self.create_subscription(Image, '/%s/image_raw' % name, lambda m, n=name: self.on_img(n, m), qos_profile_sensor_data)
        self.create_subscription(Image, '/camera_thermal/image_raw', self.on_thermal, qos_profile_sensor_data)
        self.pub_pano = self.create_publisher(Image, '/camera360/image_raw', 5)
        self.pub_ann = self.create_publisher(CompressedImage, '/camera360/annotated/compressed', 5)
        self.pub_th = self.create_publisher(Image, '/thermal/image_raw', 5)
        self.pub_pano_c = self.create_publisher(CompressedImage, '/camera360/compressed', 5)   # JPEG: big raw frames do not fit through DDS/UDP at full rate
        self.pub_th_c = self.create_publisher(CompressedImage, '/thermal/compressed', 5)
        self.nraw = 0
        self.pub_det = self.create_publisher(String, '/fyp/detections_360', 10)
        self.pub_rng = self.create_publisher(Float32, '/radar/target_range', 10)
        self.pub_vm = self.create_publisher(Detection2DArray, '/robot/detections', 10) if HAVE_VM else None
        from ultralytics import YOLO
        self.model = YOLO(self.get_parameter('model').value)
        self.pano = None
        self.create_timer(0.16, self.stitch_tick)
        self.create_timer(1.0 / float(self.get_parameter('detect_hz').value), self.detect_tick)
        self.get_logger().info('360 perception ready (vision_msgs %s)' % ('yes' if HAVE_VM else 'no, JSON only'))

    def on_img(self, name, msg):
        self.imgs[name] = msg

    def on_thermal(self, msg):
        g = cv2.cvtColor(ros_img.to_bgr(msg), cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
        col = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
        cv2.putText(col, 'SIMULATED THERMAL', (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        self.pub_th_c.publish(ros_img.bgr_to_compressed(col, msg.header.stamp, 90))
        self.nth = getattr(self, 'nth', 0) + 1
        if self.nth % 10 == 0:
            self.pub_th.publish(ros_img.bgr_to_msg(col, msg.header.stamp, 'thermal_optical'))

    def stitch_tick(self):
        if len(self.imgs) < 4:
            return
        try:
            ims = [ros_img.to_bgr(self.imgs[n]) for n, _ in pl.CAMS]
        except Exception as e:
            self.get_logger().warn('stitch: %s' % e)
            return
        self.pano = self.st.stitch(*ims)
        stamp = self.get_clock().now().to_msg()
        self.pub_pano_c.publish(ros_img.bgr_to_compressed(self.pano, stamp, 92))
        self.nraw += 1
        if self.nraw % 10 == 0:
            self.pub_pano.publish(ros_img.bgr_to_msg(self.pano, stamp, 'camera360_optical'))
        self.pub_ann.publish(ros_img.bgr_to_compressed(self.annotate(self.pano.copy()), stamp, 90))

    def annotate(self, frame):
        for d in getattr(self, 'dets', []):
            x1, y1, x2, y2 = d['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(frame, 'person %.0f deg %.1f m' % (d['bearing_deg'], d['range_m']), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        for deg in (-180, -90, 0, 90, 180):
            x = int((0.5 - deg / 360.0) * cfg.PANO_W) % cfg.PANO_W
            cv2.putText(frame, {0: 'FRONT', 90: 'LEFT', -90: 'RIGHT', 180: 'BACK', -180: 'BACK'}[deg], (min(x, cfg.PANO_W - 90), cfg.PANO_H - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
        return frame

    def detect_tick(self):
        if self.pano is None:
            return
        frame = self.pano.copy()
        res = self.model.predict(frame, classes=[0], conf=self.conf, imgsz=1280, verbose=False, device=self.device)[0]
        dets = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            brg = self.st.bearing((x1 + x2) / 2.0)
            rng = self.st.range_from_bbox(y1, y2, cfg.PERSON_H)
            dets.append(dict(conf=round(float(b.conf[0]), 2), bearing_deg=round(brg, 1), range_m=round(rng, 2),
                             bbox=[round(x1), round(y1), round(x2), round(y2)]))
        self.dets = dets
        stamp = self.get_clock().now().to_msg()
        self.pub_det.publish(String(data=json.dumps(dets)))
        self.pub_rng.publish(Float32(data=float(min((d['range_m'] for d in dets), default=-1.0))))
        if self.pub_vm is not None:
            arr = Detection2DArray()
            arr.header.stamp = stamp
            arr.header.frame_id = 'camera360_optical'
            for d in dets:
                x1, y1, x2, y2 = d['bbox']
                det = Detection2D()
                det.header = arr.header
                det.bbox.center.position.x = (x1 + x2) / 2.0
                det.bbox.center.position.y = (y1 + y2) / 2.0
                det.bbox.size_x, det.bbox.size_y = float(x2 - x1), float(y2 - y1)
                h = ObjectHypothesisWithPose()
                h.hypothesis.class_id = 'person'
                h.hypothesis.score = float(d['conf'])
                det.results.append(h)
                arr.detections.append(det)
            self.pub_vm.publish(arr)


def main():
    rclpy.init()
    n = RobotPerception()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

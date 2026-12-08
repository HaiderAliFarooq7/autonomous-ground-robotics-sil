#!/usr/bin/env python3
"""Measures the overhead-camera person-position error against Gazebo ground truth and writes calib.json.
Run while the sim is up (people walking). Uses the world state plugin (/gazebo/get_entity_state).
Procedure: detect people (YOLO) -> project foot point through the plane homography -> match to the true actor
positions -> least-squares affine correction. Reports RMS before/after on held-out samples."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import rclpy
from gazebo_msgs.srv import GetEntityState
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fyp_cfg as cfg
import ros_img
import sil_logic as sl


class Cal(Node):
    def __init__(self, dev):
        super().__init__('calibrate_camera')
        from ultralytics import YOLO
        self.model = YOLO('yolov8n.pt')
        self.dev = dev
        self.hinv = sl.pixel_to_world_matrix()
        self.img = None
        self.create_subscription(Image, '/surveillance_camera/image_raw', lambda m: setattr(self, 'img', m), qos_profile_sensor_data)
        self.cli = None
        for name in ('/gazebo/get_entity_state', '/get_entity_state'):
            c = self.create_client(GetEntityState, name)
            if c.wait_for_service(timeout_sec=3.0):
                self.cli = c
                break

    def truth(self, name):
        req = GetEntityState.Request()
        req.name = name
        req.reference_frame = 'world'
        fut = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=1.0)
        r = fut.result()
        if r is None or not r.success:
            return None
        return r.state.pose.position.x, r.state.pose.position.y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=150)
    ap.add_argument('--device', default='0')
    ap.add_argument('--out', default=os.path.expanduser('~/sil_integration/calib.json'))
    ap.add_argument('--max-secs', type=float, default=240)
    a = ap.parse_args()
    rclpy.init()
    n = Cal(int(a.device) if a.device.isdigit() else a.device)
    if n.cli is None:
        print('FAIL: no get_entity_state service (world state plugin missing)')
        return 2
    est, tru = [], []
    t0 = time.time()
    last = None
    while len(est) < a.samples and time.time() - t0 < a.max_secs:
        rclpy.spin_once(n, timeout_sec=0.1)
        m = n.img
        if m is None or m.header.stamp == last:
            continue
        last = m.header.stamp
        gts = {k: n.truth(k) for k in cfg.PEOPLE}
        gts = {k: v for k, v in gts.items() if v}
        if not gts:
            continue
        res = n.model.predict(ros_img.to_bgr(m), classes=[0], conf=0.3, imgsz=640, verbose=False, device=n.dev)[0]
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            e = sl.pixel_to_map(n.hinv, (x1 + x2) / 2.0, y2)
            k, g = min(gts.items(), key=lambda kv: math.hypot(kv[1][0] - e[0], kv[1][1] - e[1]))
            if math.hypot(g[0] - e[0], g[1] - e[1]) < 1.0:
                est.append(e)
                tru.append(g)
        time.sleep(0.2)
    print('collected %d matched samples in %.0f s' % (len(est), time.time() - t0))
    if len(est) < 20:
        print('FAIL: too few samples')
        return 3
    est, tru = np.array(est), np.array(tru)
    idx = np.random.default_rng(0).permutation(len(est))
    cut = int(0.7 * len(est))
    tr, te = idx[:cut], idx[cut:]
    cal = sl.fit_correction(est[tr], tru[tr])
    def rms(e, t, c=None):
        p = np.array([sl.apply_correction(c, x, y) for x, y in e]) if c else e
        return float(np.sqrt(((p - t) ** 2).sum(axis=1).mean()))
    cal.update(samples=len(est), rms_before_m=rms(est[te], tru[te]), rms_after_m=rms(est[te], tru[te], cal))
    cal = sl.fit_correction(est, tru) | {k: cal[k] for k in ('samples', 'rms_before_m', 'rms_after_m')}
    json.dump(cal, open(a.out, 'w'), indent=1)
    print('held-out RMS error: before %.3f m, after %.3f m -> %s' % (cal['rms_before_m'], cal['rms_after_m'], a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())

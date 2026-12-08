#!/usr/bin/env python3
"""Repeated Gazebo trials for one (controller, planner) setting on the FYP arena.
Drives A -> B -> A -> ... (first leg is a warm-up and is not recorded). Appends one CSV row per leg:
success, final error, time, path length, cross-track RMS/max to the smoothed path, min lidar range, planner time."""
import argparse
import csv
import math
import os
import time

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

A = (-3.8, -3.0)
B = (3.8, 3.0)
FIELDS = ['label', 'controller', 'planner', 'leg', 'start_x', 'start_y', 'goal_x', 'goal_y', 'success', 'final_error_m',
          'time_s', 'path_len_m', 'xte_rms_m', 'xte_max_m', 'min_lidar_m', 'wall_s']


def seg_dist(p, path):
    a, b = path[:-1], path[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.hypot(*(a + ab * t[:, None] - p).T)))


class Trials(Node):
    def __init__(self):
        super().__init__('trial_batch', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.create_subscription(String, '/tb3_loop/status', lambda m: setattr(self, 'status', m.data), 10)
        self.create_subscription(Path, '/smoothed_path', self.on_path, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.tfb = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfb, self)
        self.status, self.path, self.min_range = None, None, 99.0

    def on_path(self, m):
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses])

    def on_scan(self, m):
        r = [v for v in m.ranges if m.range_min < v < m.range_max and math.isfinite(v)]
        if r:
            self.min_range = min(self.min_range, min(r))

    def pose(self):
        try:
            t = self.tfb.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            return np.array([t.transform.translation.x, t.transform.translation.y])
        except Exception:
            return None

    def spin(self, secs):
        time.sleep(secs)

    def send(self, xy):
        m = PoseStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(xy[0]), float(xy[1])
        m.pose.orientation.w = 1.0
        self.goal_pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--controller', required=True)
    ap.add_argument('--planner', required=True)
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--out', default=os.path.expanduser('~/sil_integration/results/trials.csv'))
    ap.add_argument('--timeout', type=float, default=150.0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    new = not os.path.exists(a.out)
    rclpy.init()
    n = Trials()
    import threading
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    for _ in range(300):
        n.spin(0.1)
        if n.pose() is not None:
            break
    goals = [A, B] * ((a.n + 2) // 2 + 1)
    label = '%s_%s' % (a.controller, a.planner)
    with open(a.out, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for leg in range(a.n + 1):          # leg 0 = warm-up to A
            g = goals[leg]
            n.status, n.path, n.min_range = None, None, 99.0
            p0 = n.pose()
            if p0 is None:
                print('no pose')
                break
            n.spin(0.5)
            n.send(g)
            t0 = time.time()
            trace, last = [p0], time.time()
            while n.status is None and time.time() - t0 < a.timeout:
                n.spin(0.1)
                if time.time() - last >= 0.2:
                    p = n.pose()
                    if p is not None:
                        trace.append(p)
                    last = time.time()
            ok = n.status is not None and n.status.startswith('done')
            if n.status:
                _, err, secs = n.status.split(',')
                err, secs = float(err), float(secs)
            else:
                pe = n.pose()
                err, secs = (float(np.hypot(*(pe - np.array(g)))) if pe is not None else float('nan')), a.timeout
            tr = np.array(trace)
            plen = float(np.hypot(*np.diff(tr, axis=0).T).sum()) if len(tr) > 1 else 0.0
            if n.path is not None and len(n.path) > 1:
                d = np.array([seg_dist(p, n.path) for p in tr])
                rms, mx = float(np.sqrt((d ** 2).mean())), float(d.max())
            else:
                rms = mx = float('nan')
            print('%s leg %d/%d: %s err %.3f m, %.1f s, path %.2f m, xte rms %.3f, min lidar %.2f'
                  % (label, leg, a.n, 'OK' if ok else 'FAIL', err, secs, plen, rms, n.min_range), flush=True)
            if leg > 0:
                w.writerow(dict(label=label, controller=a.controller, planner=a.planner, leg=leg, start_x=round(p0[0], 2), start_y=round(p0[1], 2),
                                goal_x=g[0], goal_y=g[1], success=int(ok), final_error_m=round(err, 4), time_s=round(secs, 2),
                                path_len_m=round(plen, 3), xte_rms_m=round(rms, 4), xte_max_m=round(mx, 4),
                                min_lidar_m=round(n.min_range, 3), wall_s=round(time.time() - t0, 1)))
                f.flush()
            n.spin(1.5)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

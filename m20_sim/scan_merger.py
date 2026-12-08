#!/usr/bin/env python3
"""Merges the front and rear 2D lidars into one 360 deg /scan in base_link (720 beams)."""
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

N = 720
LITE3 = os.environ.get('ROBOT', 'lite3') == 'lite3'
H0 = 0.39 if LITE3 else 0.68   # lidar height above the floor when standing
BAND = (0.12, 1.05) if LITE3 else (0.22, 1.05)   # beams must stay inside this height band (obstacles are 1.2 m+, floor at 0)
EXTR = {'lidar_front': (0.20, 0.0, 0.0), 'lidar_rear': (-0.20, 0.0, math.pi)} if LITE3 else {'lidar_front': (0.32028, 0.0, 0.0), 'lidar_rear': (-0.32028, 0.0, math.pi)}
SELF = (0.40, 0.30) if LITE3 else (0.56, 0.45)


class Merger(Node):
    def __init__(self):
        super().__init__('scan_merger')
        self.last = {}
        for k in EXTR:
            self.create_subscription(LaserScan, '/%s/scan' % k, lambda m, k=k: self.cb(k, m), qos_profile_sensor_data)
        self.pub = self.create_publisher(LaserScan, '/scan', 10)
        self.rp = (0.0, 0.0)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_timer(0.1, self.tick)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        self.rp = (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))

    def tilt_limit(self):
        """max trustworthy range per beam: a tilted body points the 2-D lidar at the floor or over the obstacles,
        which painted false free-space wedges through walls in the map (and phantom floor obstacles)"""
        roll, pitch = self.rp
        a = -math.pi + np.arange(N) * 2 * math.pi / N
        dz = -math.sin(pitch) * np.cos(a) + math.cos(pitch) * math.sin(roll) * np.sin(a)
        lim = np.full(N, np.inf, np.float32)
        up, dn = dz > 1e-4, dz < -1e-4
        lim[up] = (BAND[1] - H0) / dz[up]
        lim[dn] = (BAND[0] - H0) / dz[dn]
        return lim

    def cb(self, k, m):
        self.last[k] = m

    def tick(self):
        if len(self.last) < 2:
            return
        out = np.full(N, np.inf, np.float32)
        blocked = np.zeros(N, bool)
        stamp = max((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.header.stamp) for m in self.last.values())[1]
        for k, m in self.last.items():
            ox, oy, yaw = EXTR[k]
            r = np.asarray(m.ranges, np.float32)
            a = yaw + m.angle_min + np.arange(len(r)) * m.angle_increment
            ok = np.isfinite(r) & (r > m.range_min) & (r < m.range_max)
            x, y = ox + r[ok] * np.cos(a[ok]), oy + r[ok] * np.sin(a[ok])
            keep = ~((np.abs(x) < SELF[0]) & (np.abs(y) < SELF[1]))   # ignore the robot's own body/legs/wheels
            bx, by = x[~keep], y[~keep]
            blocked[np.clip(((np.arctan2(by, bx) + math.pi) / (2 * math.pi) * N).astype(int), 0, N - 1)] = True
            x, y = x[keep], y[keep]
            ang, rng = np.arctan2(y, x), np.hypot(x, y)
            idx = np.clip(((ang + math.pi) / (2 * math.pi) * N).astype(int), 0, N - 1)
            np.minimum.at(out, idx, rng.astype(np.float32))
        # fill single-bin gaps (parallax between the two lidars) from the neighbours so they never read as free space
        gap = np.isinf(out)
        for _ in range(3):
            l, r_ = np.roll(out, 1), np.roll(out, -1)
            fill = np.isinf(out) & np.isfinite(l) & np.isfinite(r_)
            out[fill] = np.minimum(l, r_)[fill]
        out[blocked & np.isinf(out)] = np.nan
        out[out > self.tilt_limit()] = np.nan      # unknown, neither obstacle nor free
        s = LaserScan()
        s.header.stamp, s.header.frame_id = stamp, 'base_link'
        s.angle_min, s.angle_max, s.angle_increment = -math.pi, math.pi, 2 * math.pi / N
        s.range_min, s.range_max, s.scan_time = 0.2, 15.0, 0.1
        s.ranges = out.tolist()
        self.pub.publish(s)


def main():
    rclpy.init()
    n = Merger()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == '__main__':
    main()

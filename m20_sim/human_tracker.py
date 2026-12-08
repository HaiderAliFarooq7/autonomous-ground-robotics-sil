#!/usr/bin/env python3
"""Tracks people seen by the 360 camera, estimates their velocity, and makes the planner avoid where they WILL be.
 in : /fyp/detections_360 (bearing, range), /scan, /plan
 out: /scan_nav  (the lidar scan plus predicted positions of moving people; Nav2 costmaps use this one)
      /person_activity (for the dashboard), /m20/reply (notices)"""
import json
import math
import time

import numpy as np
import rclpy
import tf2_ros
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

HORIZON = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)   # seconds ahead
RADIUS = 0.45                                 # person + margin
MOVING = 0.25                                 # m/s


class Tracker(Node):
    def __init__(self):
        super().__init__('human_tracker')
        self.tfb = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfb, self)
        self.tracks = {}
        self.nid = 1
        self.plan = []
        self.last_warn = 0.0
        self.create_subscription(String, '/fyp/detections_360', self.on_det, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.pub_scan = self.create_publisher(LaserScan, '/scan_nav', qos_profile_sensor_data)
        self.pub_act = self.create_publisher(String, '/person_activity', 10)
        self.pub_reply = self.create_publisher(String, '/m20/reply', 10)
        self.create_timer(0.5, self.tick)

    def pose(self):
        try:
            t = self.tfb.lookup_transform('map', 'base_link', rclpy.time.Time())
            q = t.transform.rotation
            return (t.transform.translation.x, t.transform.translation.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        except Exception:
            return None

    def on_det(self, m):
        p = self.pose()
        if p is None:
            return
        try:
            ds = json.loads(m.data)
        except Exception:
            return
        now = time.time()
        used = set()
        for d in ds:
            a = p[2] + math.radians(d['bearing_deg'])
            x, y = p[0] + d['range_m'] * math.cos(a), p[1] + d['range_m'] * math.sin(a)
            best, bd = None, 1.2
            for i, t in self.tracks.items():
                if i in used:
                    continue
                dd = math.hypot(t['x'] + t['vx'] * (now - t['t']) - x, t['y'] + t['vy'] * (now - t['t']) - y)
                if dd < bd:
                    best, bd = i, dd
            if best is None:
                self.tracks[self.nid] = dict(x=x, y=y, vx=0.0, vy=0.0, t=now, t0=now)
                used.add(self.nid)
                self.nid += 1
            else:
                t = self.tracks[best]
                dt = now - t['t']
                if dt > 0.15:
                    t['vx'] = 0.6 * t['vx'] + 0.4 * (x - t['x']) / dt
                    t['vy'] = 0.6 * t['vy'] + 0.4 * (y - t['y']) / dt
                    t['x'], t['y'], t['t'] = x, y, now
                used.add(best)

    def on_plan(self, m):
        self.plan = [(q.pose.position.x, q.pose.position.y) for q in m.poses]

    def moving_people(self):
        now = time.time()
        out = []
        for i, t in list(self.tracks.items()):
            if now - t['t'] > 2.5:
                del self.tracks[i]
                continue
            sp = math.hypot(t['vx'], t['vy'])
            if sp > MOVING and sp < 4.0 and now - t['t'] < 1.5:
                out.append((i, t, sp))
        return out

    def tick(self):
        now = time.time()
        for i, t in self.tracks.items():
            sp = math.hypot(t['vx'], t['vy'])
            self.pub_act.publish(String(data='%d,%s,%.2f,%.2f,%.2f' % (i, 'WALKING' if sp > MOVING else 'STATIC', t['x'], t['y'], sp)))
        mv = self.moving_people()
        if self.plan and mv and now - self.last_warn > 6.0:
            for i, t, sp in mv:
                s = 0.0
                for k in range(1, min(len(self.plan), 120)):
                    s += math.hypot(self.plan[k][0] - self.plan[k - 1][0], self.plan[k][1] - self.plan[k - 1][1])
                    if s > 5.0:
                        break
                    tt = min(s / 0.4, 3.0)
                    if math.hypot(self.plan[k][0] - (t['x'] + t['vx'] * tt), self.plan[k][1] - (t['y'] + t['vy'] * tt)) < 0.9:
                        self.pub_reply.publish(String(data='Person #%d (%.1f m/s) will cross my path in %.1f s - rerouting.' % (i, sp, tt)))
                        self.last_warn = now
                        break
                if now == self.last_warn:
                    break

    def on_scan(self, m):
        p = self.pose()
        mv = self.moving_people()
        if p is None or not mv:
            self.pub_scan.publish(m)
            return
        r = np.array(m.ranges, np.float32)
        N = len(r)
        c, s = math.cos(p[2]), math.sin(p[2])
        now = time.time()
        for _, t, sp in mv:
            for tt in HORIZON:
                px = t['x'] + t['vx'] * (now - t['t'] + tt)
                py = t['y'] + t['vy'] * (now - t['t'] + tt)
                dx, dy = px - p[0], py - p[1]
                bx, by = c * dx + s * dy, -s * dx + c * dy
                d = math.hypot(bx, by)
                if d < 0.9 or d > 8.0:
                    continue
                a = math.atan2(by, bx)
                half = math.asin(min(RADIUS / d, 1.0))
                i0 = int(round((a - half - m.angle_min) / m.angle_increment))
                i1 = int(round((a + half - m.angle_min) / m.angle_increment))
                for i in range(i0, i1 + 1):
                    j = i % N
                    if not np.isfinite(r[j]) or r[j] > d:
                        r[j] = d
        m2 = LaserScan()
        m2.header = m.header
        m2.angle_min, m2.angle_max, m2.angle_increment = m.angle_min, m.angle_max, m.angle_increment
        m2.time_increment, m2.scan_time, m2.range_min, m2.range_max = m.time_increment, m.scan_time, m.range_min, m.range_max
        m2.ranges = r.tolist()
        self.pub_scan.publish(m2)


def main():
    rclpy.init()
    n = Tracker()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == '__main__':
    main()

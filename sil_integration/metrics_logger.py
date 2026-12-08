#!/usr/bin/env python3
import csv
import math
import os
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


class MetricsLogger(Node):
    def __init__(self):
        super().__init__('metrics_logger')
        self.declare_parameter('out_dir', os.path.expanduser('~/sil_logs'))
        self.declare_parameter('image_topic', '/surveillance_camera/image_raw')
        self.declare_parameter('label', 'run')
        out = self.get_parameter('out_dir').value
        os.makedirs(out, exist_ok=True)
        label = self.get_parameter('label').value
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.f = open(os.path.join(out, 'events_%s_%s.csv' % (label, stamp)), 'w', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(['sim_time', 'event', 'a', 'b', 'c'])
        self.frames = 0
        self.t0 = None
        self.goal_t = None
        self.dist = 0.0
        self.last_xy = None
        self.create_subscription(Image, self.get_parameter('image_topic').value, self.on_img, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_pose, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.create_subscription(String, '/tb3_loop/status', self.on_status, 10)
        self.create_subscription(String, '/person_activity', self.on_act, 10)
        self.create_timer(5.0, self.fps)
        self.create_timer(1.0, self.pose_row)
        self.cur = None

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def row(self, ev, a='', b='', c=''):
        self.w.writerow(['%.2f' % self.now(), ev, a, b, c])
        self.f.flush()

    def on_img(self, m):
        self.frames += 1
        if self.t0 is None:
            self.t0 = self.now()

    def fps(self):
        if self.t0 is not None and self.now() > self.t0:
            self.row('camera_fps', '%.2f' % (self.frames / (self.now() - self.t0)))

    def pose_row(self):
        if self.cur is not None:
            self.row('pose', '%.3f' % self.cur[0], '%.3f' % self.cur[1])

    def on_pose(self, m):
        p = m.pose.pose.position
        self.cur = (p.x, p.y)
        if self.last_xy is not None and self.goal_t is not None:
            self.dist += math.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
        self.last_xy = (p.x, p.y)

    def on_goal(self, m):
        self.goal_t = self.now()
        self.dist = 0.0
        self.row('goal', '%.2f' % m.pose.position.x, '%.2f' % m.pose.position.y)

    def on_act(self, m):
        self.row('activity', m.data)

    def on_status(self, m):
        parts = m.data.split(',')
        if parts and parts[0] == 'done' and self.goal_t is not None:
            self.row('reached', parts[1] if len(parts) > 1 else '', '%.2f' % (self.now() - self.goal_t), '%.2f' % self.dist)
            self.goal_t = None


def main():
    rclpy.init()
    n = MetricsLogger()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    n.f.close()
    try:
        n.destroy_node()
        rclpy.shutdown()
    except Exception:
        pass


if __name__ == '__main__':
    main()

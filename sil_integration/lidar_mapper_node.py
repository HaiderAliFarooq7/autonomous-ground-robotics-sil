#!/usr/bin/env python3
"""Builds a room occupancy map from /scan using the robot pose from TF (map -> scan frame).
Publishes /lidar_map (OccupancyGrid, 1 Hz), /lidar_map/stats (JSON). Save with the service topic /lidar_map/save."""
import json
import math
import os
import sys
import time

import numpy as np
import rclpy
import tf2_ros
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fyp_cfg as cfg
import mapper_logic as ml


class LidarMapper(Node):
    def __init__(self):
        super().__init__('lidar_mapper')
        a = cfg.ARENA
        d = self.declare_parameter
        d('x0', a['x0'] - 0.5); d('y0', a['y0'] - 0.5); d('x1', a['x1'] + 0.5); d('y1', a['y1'] + 0.5)
        d('frame', 'odom'); d('res', 0.05); d('truth_yaml', ''); d('save_dir', os.path.expanduser('~/maps'))
        g = lambda k: self.get_parameter(k).value
        self.m = ml.GridMapper(g('x0'), g('y0'), g('x1'), g('y1'), g('res'))
        self.save_dir = g('save_dir')
        self.floors = [self.m, ml.GridMapper(g('x0'), g('y0'), g('x1'), g('y1'), g('res'))]
        self.floor, self.z = 0, 0.57
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.truth = None
        if g('truth_yaml'):
            try:
                self.truth = self.rasterise_truth(g('truth_yaml'))
            except Exception as e:
                self.get_logger().warn('no truth map: %s' % e)
        self.tfb = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfb, self)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(String, '/lidar_map/cmd', self.on_cmd, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(OccupancyGrid, '/lidar_map', latched)
        self.pub_stats = self.create_publisher(String, '/lidar_map/stats', 10)
        self.create_timer(1.0, self.publish)
        self.last = 0.0
        self.get_logger().info('lidar mapper ready: %dx%d cells @ %.2f m' % (self.m.W, self.m.H, self.m.res))

    def rasterise_truth(self, yaml_path):
        import cv2
        import yaml
        meta = yaml.safe_load(open(yaml_path))
        img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(yaml_path)), meta['image']), cv2.IMREAD_GRAYSCALE)
        img = img[::-1]
        tg = np.full(img.shape, -1, np.int8)
        tg[img > 250] = 0
        tg[img < 10] = 100
        same = (img.shape == (self.m.H, self.m.W) and abs(meta['origin'][0] - self.m.x0) < 1e-3
                and abs(meta['origin'][1] - self.m.y0) < 1e-3)
        if not same:
            raise ValueError('truth map extents differ from mapper grid')
        return tg

    def on_odom(self, msg):
        self.z = msg.pose.pose.position.z
        xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if getattr(self, 'xy', None) and math.hypot(xy[0] - self.xy[0], xy[1] - self.xy[1]) > 0.3:
            self.skip_until = time.time() + 1.5     # pose jumped (relocalisation / reset): scans are not aligned for a moment
        self.xy = xy
        q = msg.pose.pose.orientation
        self.tilt = abs(1 - 2 * (q.x * q.x + q.y * q.y))   # cos(tilt)
        if self.z > 1.4:
            self.floor = 1
        elif self.z < 0.75:
            self.floor = 0
        self.m = self.floors[self.floor]

    def on_scan(self, msg):
        if 0.75 <= self.z <= 1.4:
            return   # on the stairs: do not mix the two floors
        if time.time() < getattr(self, 'skip_until', 0.0):
            return
        if getattr(self, 'tilt', 1.0) < 0.985:
            return   # body tilted > 10 deg (fall, bump): the scan plane is not horizontal
        now = time.time()
        if now - self.last < 0.1:
            return
        try:
            t = self.tfb.lookup_transform(self.get_parameter('frame').value, msg.header.frame_id, msg.header.stamp, timeout=rclpy.duration.Duration(seconds=0.05))
        except Exception:
            return
        self.last = now
        q = t.transform.rotation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.m.update(t.transform.translation.x, t.transform.translation.y, float(yaw),
                      msg.angle_min, msg.angle_increment, msg.ranges, msg.range_min, msg.range_max)

    def on_cmd(self, msg):
        if msg.data == 'save':
            os.makedirs(self.save_dir, exist_ok=True)
            p = os.path.join(self.save_dir, 'room_%s' % time.strftime('%Y%m%d_%H%M%S'))
            self.m.save(p)
            self.m.save(os.path.join(self.save_dir, 'room_latest'))
            self.get_logger().info('map saved: %s.yaml' % p)
        elif msg.data == 'reset':
            self.m.lo[:] = 0
            self.m.scans = 0

    def publish(self):
        g = self.m.grid()
        og = OccupancyGrid()
        og.header.frame_id = 'map'
        og.header.stamp = self.get_clock().now().to_msg()
        og.info.resolution = self.m.res
        og.info.width, og.info.height = self.m.W, self.m.H
        og.info.origin.position.x, og.info.origin.position.y = self.m.x0, self.m.y0
        og.info.origin.orientation.w = 1.0
        og.data = g.flatten().tolist()
        self.pub.publish(og)
        st = dict(scans=self.m.scans, known_cells=int((g >= 0).sum()))
        if self.truth is not None:
            st.update(ml.score(self.m, self.truth))
        self.pub_stats.publish(String(data=json.dumps(st)))


def main():
    rclpy.init()
    n = LidarMapper()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""odom -> base_link TF from /odom, static base_link -> base_footprint and base_link -> sensor frames,
and (unless SLAM provides it) static identity map -> odom."""
import math
import sys

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

STATIC = [('base_link', 'base_footprint', (0, 0, -0.59), 0.0),
          ('base_link', 'lidar_front', (0.32028, 0, 0.11), 0.0), ('base_link', 'lidar_rear', (-0.32028, 0, 0.11), math.pi),
          ('base_link', 'cam_front', (0.37646, 0, 0.03738), 0.0), ('base_link', 'cam_rear', (-0.37646, 0, 0.03738), math.pi),
          ('base_link', 'camera360', (0, 0, 0.22), 0.0)]


def tfmsg(stamp, parent, child, xyz, yaw=0.0, quat=None):
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = [float(v) for v in xyz]
    if quat is None:
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    else:
        t.transform.rotation = quat
    return t


class OdomTf(Node):
    def __init__(self):
        super().__init__('odom_tf')
        self.declare_parameter('publish_map_odom', True)
        self.br = TransformBroadcaster(self)
        self.sbr = StaticTransformBroadcaster(self)
        st = [tfmsg(self.get_clock().now().to_msg(), p, c, x, y) for p, c, x, y in STATIC]
        if self.get_parameter('publish_map_odom').value:
            st.append(tfmsg(self.get_clock().now().to_msg(), 'map', 'odom', (0, 0, 0)))
        self.sbr.sendTransform(st)
        self.create_subscription(Odometry, '/odom', self.cb, 20)

    def cb(self, m):
        p = m.pose.pose
        self.br.sendTransform(tfmsg(m.header.stamp, 'odom', 'base_link', (p.position.x, p.position.y, p.position.z), quat=p.orientation))


def main():
    rclpy.init()
    n = OdomTf()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == '__main__':
    main()

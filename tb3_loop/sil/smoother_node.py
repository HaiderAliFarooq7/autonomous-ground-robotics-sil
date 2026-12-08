import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path

import common
from tb3mil.trajectory.bspline import BSplineTrajectoryGenerator


class PathSmoother(Node):
    def __init__(self):
        super().__init__('path_smoother')
        self.declare_parameter('map_yaml', '~/turtlebot3_world_map.yaml')
        self.declare_parameter('cell', 0.1)
        self.declare_parameter('radius', 0.105)
        self.declare_parameter('margin', 0.03)
        self.gm = common.load_inflated_map(self.get_parameter('map_yaml').value,
                                           self.get_parameter('cell').value,
                                           self.get_parameter('radius').value,
                                           self.get_parameter('margin').value)
        self.gen = BSplineTrajectoryGenerator(degree=3)
        self.raw = None
        self.pruned = None
        self.pub = self.create_publisher(Path, '/smoothed_path', 10)
        self.create_subscription(Path, '/raw_path', self.on_raw, 10)
        self.create_subscription(Path, '/planned_path', self.on_pruned, 10)
        self.get_logger().info('smoother ready')

    def on_raw(self, msg):
        self.raw = msg
        self.try_process()

    def on_pruned(self, msg):
        self.pruned = msg
        self.try_process()

    def try_process(self):
        if self.raw is None or self.pruned is None:
            return
        if self.raw.header.stamp != self.pruned.header.stamp:
            return
        raw_pts = common.path_points(self.raw)
        pr_pts = common.path_points(self.pruned)
        self.raw = None
        self.pruned = None
        traj, label, ok = common.smooth_with_fallback(self.gm, self.gen, raw_pts, pr_pts)
        stamp = self.get_clock().now().to_msg()
        self.pub.publish(common.make_path(traj[:, :2], stamp, yaws=traj[:, 2]))
        self.get_logger().info('Smoothed path: %d points from %s, collision free: %s' % (len(traj), label, ok))


def main():
    rclpy.init()
    node = PathSmoother()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


main()

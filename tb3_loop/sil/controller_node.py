import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from std_msgs.msg import String
import tf2_ros

import common
from tb3mil.control.path_follower import PathFollower


class SmartPathController(Node):
    def __init__(self):
        super().__init__('tb3_mpc_controller')
        self.declare_parameter('controller', 'pid')
        self.declare_parameter('output_topic', '/cmd_vel_nav_smoothed')
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('v_max', 0.26)
        self.declare_parameter('w_max', 1.82)
        rate = self.get_parameter('rate_hz').value
        self.follower = PathFollower(dt=1.0 / rate,
                                     v_max=self.get_parameter('v_max').value,
                                     w_max=self.get_parameter('w_max').value,
                                     mode=self.get_parameter('controller').value, final_tol=0.15)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(Twist, self.get_parameter('output_topic').value, 10)
        self.status_pub = self.create_publisher(String, '/tb3_loop/status', 10)
        self.create_subscription(Path, '/smoothed_path', self.on_path, 10)
        self.create_timer(1.0 / rate, self.loop)
        self.goal = None
        self.t_start = None
        self.get_logger().info('controller ready (%s), publishing on %s' % (self.get_parameter('controller').value, self.get_parameter('output_topic').value))

    def on_path(self, msg):
        pts = np.array([[p.pose.position.x, p.pose.position.y, common.quat_to_yaw(p.pose.orientation)]
                        for p in msg.poses])
        if len(pts) == 0:
            return
        self.follower.set_path(pts)
        self.goal = pts[-1][:2]
        self.t_start = self.get_clock().now()
        self.get_logger().info('new path: %d points, goal (%.2f, %.2f)' % (len(pts), self.goal[0], self.goal[1]))

    def loop(self):
        if not self.follower.active:
            return
        pose = common.robot_pose(self.tf_buffer)
        if pose is None:
            return
        v, w, status = self.follower.step(*pose)
        cmd = Twist()
        cmd.linear.x = v
        cmd.angular.z = w
        self.cmd_pub.publish(cmd)
        if status in ('done', 'timeout'):
            err = float(np.hypot(pose[0] - self.goal[0], pose[1] - self.goal[1]))
            secs = (self.get_clock().now() - self.t_start).nanoseconds / 1e9
            self.status_pub.publish(String(data='%s,%.3f,%.2f' % (status, err, secs)))
            if status == 'done':
                self.get_logger().info('GOAL REACHED: error %.3f m, %.1f s' % (err, secs))
            else:
                self.get_logger().warn('TIMEOUT: error %.3f m after %.1f s' % (err, secs))


def main():
    rclpy.init()
    node = SmartPathController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


main()

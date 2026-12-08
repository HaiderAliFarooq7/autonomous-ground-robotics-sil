#!/usr/bin/env python3
"""Safety gate between the command mux and the robot.
Clamps speed, and sends zero if no fresh command arrived (the simulator and the real robot keep the last velocity otherwise).
Works for the sim (out /cmd_vel) and the real M20 (-p out_topic:=/rl_deploy/cmd_vel)."""
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class Watchdog(Node):
    def __init__(self):
        super().__init__('cmd_watchdog')
        d = self.declare_parameter
        d('in_topic', '/cmd_vel_mux'); d('out_topic', '/cmd_vel_safe'); d('timeout', 0.3); d('rate', 50.0)
        d('max_vx', 0.7); d('max_vy', 0.5); d('max_wz', 0.7)
        g = lambda k: self.get_parameter(k).value
        self.lim = (float(g('max_vx')), float(g('max_vy')), float(g('max_wz')))
        self.to = float(g('timeout'))
        self.last = None
        self.t = 0.0
        self.pub = self.create_publisher(Twist, g('out_topic'), 10)
        self.create_subscription(Twist, g('in_topic'), self.cb, 10)
        self.create_timer(1.0 / float(g('rate')), self.tick)

    def cb(self, m):
        self.last = m
        self.t = self.get_clock().now().nanoseconds / 1e9

    def tick(self):
        out = Twist()
        now = self.get_clock().now().nanoseconds / 1e9
        if self.last is not None and now - self.t < self.to:
            c = lambda v, l: max(-l, min(l, v))
            out.linear.x = c(self.last.linear.x, self.lim[0])
            out.linear.y = c(self.last.linear.y, self.lim[1])
            out.angular.z = c(self.last.angular.z, self.lim[2])
        self.pub.publish(out)


def main():
    rclpy.init()
    n = Watchdog()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == '__main__':
    main()

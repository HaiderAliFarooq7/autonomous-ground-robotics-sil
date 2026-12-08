#!/usr/bin/env python3
"""/clock_gz (one message per physics step, up to 2000 per second) -> /clock at most every 4 ms of simulated time.
Every ROS node that uses simulated time processes each /clock message; at the 0.5 ms physics step the full rate cost
~40 % of a CPU core per node. 250 Hz is plenty for the 50 Hz walking policy and Nav2 (20 Hz)."""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rosgraph_msgs.msg import Clock

PERIOD_NS = 4_000_000


class Relay(Node):
    def __init__(self):
        super().__init__('clock_relay')
        self.pub = self.create_publisher(Clock, '/clock', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
        self.create_subscription(Clock, '/clock_gz', self.cb, QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST))
        self.last = -1

    def cb(self, m):
        t = m.clock.sec * 1_000_000_000 + m.clock.nanosec
        if self.last < 0 or t - self.last >= PERIOD_NS or t < self.last:     # t < last: simulation was reset
            self.last = t
            self.pub.publish(m)


def main():
    rclpy.init()
    n = Relay()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Autonomous survey: drives the robot through cfg.SURVEY waypoints (so the lidar mapper sees the whole room).
Control: publish 'start' / 'stop' on /survey/cmd. State on /survey/state (JSON)."""
import json
import os
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fyp_cfg as cfg


class Survey(Node):
    def __init__(self):
        super().__init__('survey_node')
        self.declare_parameter('leg_timeout', 150.0)
        self.declare_parameter('plan_wait', 4.0)
        self.pts = list(cfg.SURVEY)
        self.idx = -1
        self.state = 'idle'
        self.sent_at = 0.0
        self.got_plan = False
        self.pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.state_pub = self.create_publisher(String, '/survey/state', 10)
        self.create_subscription(String, '/survey/cmd', self.on_cmd, 10)
        self.create_subscription(String, '/tb3_loop/status', self.on_status, 10)
        self.create_subscription(Path, '/planned_path', self.on_plan, 10)
        self.create_timer(1.0, self.tick)
        self.get_logger().info('survey ready: %d waypoints' % len(self.pts))

    def on_cmd(self, msg):
        if msg.data == 'start' and self.state != 'running':
            self.state, self.idx = 'running', -1
            self.next_leg()
        elif msg.data == 'stop':
            self.state = 'idle'

    def on_plan(self, _):
        self.got_plan = True

    def on_status(self, msg):
        if self.state == 'running' and time.time() - self.sent_at > 1.0 and self.got_plan:
            self.next_leg()

    def next_leg(self):
        self.idx += 1
        if self.idx >= len(self.pts):
            self.state = 'done'
            self.get_logger().info('survey finished')
            return
        x, y = self.pts[self.idx]
        g = PoseStamped()
        g.header.frame_id = 'map'
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x, g.pose.position.y = float(x), float(y)
        g.pose.orientation.w = 1.0
        self.got_plan = False
        self.sent_at = time.time()
        self.pub.publish(g)
        self.get_logger().info('survey leg %d/%d -> (%.1f, %.1f)' % (self.idx + 1, len(self.pts), x, y))

    def tick(self):
        if self.state == 'running':
            age = time.time() - self.sent_at
            if (not self.got_plan and age > float(self.get_parameter('plan_wait').value)) or age > float(self.get_parameter('leg_timeout').value):
                self.get_logger().warn('leg %d skipped (%s)' % (self.idx + 1, 'no plan' if not self.got_plan else 'timeout'))
                self.next_leg()
        self.state_pub.publish(String(data=json.dumps(dict(state=self.state, idx=max(self.idx, 0) + (1 if self.state == 'done' else 0) if self.state != 'idle' else 0, total=len(self.pts)))))


def main():
    rclpy.init()
    n = Survey()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

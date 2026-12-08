#!/usr/bin/env python3
"""Simulated person: walks / runs between random places over the whole ground floor, plans around furniture and walls (A*),
treats the robot as a solid obstacle (waits, steps back or walks around it) and never passes through it."""
import heapq
import math
import random

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

import terrain as T

RES = 0.1
R_HUMAN = 0.42


class Human(Node):
    def __init__(self):
        super().__init__('human_sim')
        x0, y0, x1, y1 = T.ARENA
        self.x0, self.y0 = x0, y0
        self.W, self.H = int((x1 - x0) / RES), int((y1 - y0) / RES)
        gx, gy = np.meshgrid(x0 + (np.arange(self.W) + .5) * RES, y0 + (np.arange(self.H) + .5) * RES)
        occ = (gx < x0 + 0.3) | (gx > x1 - 0.3) | (gy < y0 + 0.3) | (gy > y1 - 0.3)
        rects, circs = T.human_obstacles()
        for a, b, c, d in rects:
            occ |= (gx > a - R_HUMAN) & (gx < c + R_HUMAN) & (gy > b - R_HUMAN) & (gy < d + R_HUMAN)
        for x, y, r in circs:
            occ |= (gx - x) ** 2 + (gy - y) ** 2 < (r + R_HUMAN) ** 2
        self.gx, self.gy, self.static = gx, gy, occ
        self.pose = None
        self.robot = None
        self.path = []
        self.goal = None
        self.v = 1.0
        self.pause_until = 0.0
        self.wait_since = None
        self.back_until = 0.0
        self.last_prog = (0.0, None)
        self.rng = random.Random(7)
        self.create_subscription(Odometry, '/person/odom', self.on_me, 10)
        self.create_subscription(Odometry, '/odom', self.on_robot, 10)
        self.pub = self.create_publisher(Twist, '/person/cmd_vel', 10)
        self.create_timer(0.05, self.tick)
        self.get_logger().info('human_sim ready: %d x %d grid' % (self.W, self.H))

    def on_me(self, m):
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, math.atan2(2 * (p.orientation.w * p.orientation.z), 1 - 2 * p.orientation.z ** 2))

    def on_robot(self, m):
        self.robot = (m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z)

    def cell(self, x, y):
        return int((x - self.x0) / RES), int((y - self.y0) / RES)

    def grid_with_robot(self, radius):
        g = self.static
        if self.robot is not None and self.robot[2] < 1.4:
            g = g | ((self.gx - self.robot[0]) ** 2 + (self.gy - self.robot[1]) ** 2 < radius ** 2)
        return g

    def astar(self, start, goal, g):
        sx, sy = self.cell(*start)
        tx, ty = self.cell(*goal)
        if not (0 <= sx < self.W and 0 <= sy < self.H and 0 <= tx < self.W and 0 <= ty < self.H) or g[ty, tx]:
            return None
        if g[sy, sx]:
            g = g.copy()
            g[max(0, sy - 3):sy + 4, max(0, sx - 3):sx + 4] = False
        pq = [(0.0, 0.0, sx, sy)]
        came = {}
        cost = {(sx, sy): 0.0}
        nb = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while pq:
            f, c, x, y = heapq.heappop(pq)
            if (x, y) == (tx, ty):
                p = [(x, y)]
                while p[-1] in came:
                    p.append(came[p[-1]])
                p.reverse()
                return [(self.x0 + (a + .5) * RES, self.y0 + (b + .5) * RES) for a, b in p[::3]] + [goal]
            if c > cost.get((x, y), 1e9):
                continue
            for dx, dy, w in nb:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.W and 0 <= ny < self.H and not g[ny, nx]:
                    nc = c + w
                    if nc < cost.get((nx, ny), 1e9):
                        cost[(nx, ny)] = nc
                        came[(nx, ny)] = (x, y)
                        heapq.heappush(pq, (nc + math.hypot(tx - nx, ty - ny), nc, nx, ny))
        return None

    def new_goal(self, now):
        for _ in range(40):
            x = self.rng.uniform(self.x0 + 1, self.x0 + self.W * RES - 1)
            y = self.rng.uniform(self.y0 + 1, self.y0 + self.H * RES - 1)
            cx, cy = self.cell(x, y)
            if self.static[cy, cx] or math.hypot(x - self.pose[0], y - self.pose[1]) < 4.0:
                continue
            p = self.astar(self.pose[:2], (x, y), self.static)
            if p:
                self.path, self.goal = p, (x, y)
                self.v = self.rng.choice([0.9, 1.1, 1.3, 2.0, 2.2])
                self.last_prog = (now, self.pose[:2])
                return

    def tick(self):
        if self.pose is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        t = Twist()
        px, py, yaw = self.pose
        if now < self.pause_until:
            self.pub.publish(t)
            return
        if now < self.back_until:
            t.linear.x = -0.5
            self.pub.publish(t)
            return
        if not self.path:
            self.new_goal(now)
            if not self.path:
                self.pub.publish(t)
                return
        # robot in the way?
        if self.robot is not None and self.robot[2] < 1.4:
            rx, ry = self.robot[0] - px, self.robot[1] - py
            d = math.hypot(rx, ry)
            ahead = abs(math.atan2(math.sin(math.atan2(ry, rx) - yaw), math.cos(math.atan2(ry, rx) - yaw))) < 1.2
            if d < 1.3 and ahead:
                if self.wait_since is None:
                    self.wait_since = now
                waited = now - self.wait_since
                if waited > 3.0:
                    self.back_until = now + 1.0
                    self.wait_since = None
                    p = self.astar((px, py), self.goal, self.grid_with_robot(1.0))
                    self.path = p or []
                    self.get_logger().info('person: robot blocking, stepping back and %s' % ('walking around' if p else 'choosing another goal'))
                self.pub.publish(t)       # wait
                return
            self.wait_since = None
            if d < 3.0 and self.path:
                # path passes through the robot's zone: re-plan around it
                for q in self.path[:12]:
                    if math.hypot(q[0] - self.robot[0], q[1] - self.robot[1]) < 0.9:
                        p = self.astar((px, py), self.goal, self.grid_with_robot(1.0))
                        self.path = p or []
                        break
        while len(self.path) > 1 and math.hypot(self.path[0][0] - px, self.path[0][1] - py) < 0.6:
            self.path.pop(0)
        if not self.path or math.hypot(self.goal[0] - px, self.goal[1] - py) < 0.5:
            self.path, self.pause_until = [], now + self.rng.uniform(0.0, 3.0)
            self.pub.publish(t)
            return
        tx, ty = self.path[0]
        err = math.atan2(math.sin(math.atan2(ty - py, tx - px) - yaw), math.cos(math.atan2(ty - py, tx - px) - yaw))
        t.angular.z = max(-2.5, min(2.5, 2.5 * err))
        t.linear.x = self.v * max(0.0, math.cos(err)) if abs(err) < 1.0 else 0.0
        self.pub.publish(t)
        if now - self.last_prog[0] > 6.0:
            if self.last_prog[1] and math.hypot(px - self.last_prog[1][0], py - self.last_prog[1][1]) < 0.3:
                self.path = []
            self.last_prog = (now, (px, py))


def main():
    rclpy.init()
    n = Human()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

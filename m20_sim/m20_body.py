#!/usr/bin/env python3
"""M20 body servo layer. Turns /cmd_vel_safe into wheel speeds, drives the 12 leg servos (hip-x/hip-y/knee) by 2-link inverse
kinematics for the requested posture (height / pitch / roll), adds lean on acceleration, and holds body height/attitude.
Posture commands (String on /m20/posture): stand, crouch, sit, head_down, head_up, lean_left, lean_right, level, tall."""
import math

import rclpy
import terrain as T
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64, String

L1 = L2 = 0.25
R = 0.09
HX = 0.3141
YW = 0.27
H_STAND = 0.57
POSTURES = {'stand': (0.57, 0.0, 0.0), 'lie_down': (0.21, 0.0, 0.0), 'damping': (0.21, 0.0, 0.0), 'level': (None, 0.0, 0.0), 'crouch': (0.38, 0.0, 0.0), 'sit': (0.32, -0.12, 0.0),
            'tall': (0.585, 0.0, 0.0), 'crawl': (0.24, 0.0, 0.0), 'head_down': (None, 0.28, 0.0), 'head_up': (None, -0.22, 0.0),
            'lean_left': (None, None, -0.16), 'lean_right': (None, None, 0.16)}
LEGS = (('fl', 1, 1), ('fr', 1, -1), ('hl', -1, 1), ('hr', -1, -1))


def leg_ik(D, phi, front):
    D = max(0.16, min(D, 0.495))
    c = max(-1.0, min(1.0, (D * D - L1 * L1 - L2 * L2) / (2 * L1 * L2)))
    beta = math.acos(c)
    q2 = beta if front else -beta     # official M20 stand: front hip-y -0.28 / knee +0.57, rear mirrored (knees point to the body centre)
    q1 = phi - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return q1, q2


def quat_rp(q):
    sr = 2 * (q.w * q.x + q.y * q.z)
    cr = 1 - 2 * (q.x * q.x + q.y * q.y)
    sp = max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))
    return math.atan2(sr, cr), math.asin(sp)


class Body(Node):
    def __init__(self):
        super().__init__('m20_body')
        self.h, self.th, self.ph = H_STAND, 0.0, 0.0
        self.tgt = [H_STAND, 0.0, 0.0]
        self.cmd = Twist()
        self.t_cmd = 0.0
        self.z = H_STAND
        self.x = self.y = self.yaw = 0.0
        self.roll = self.pitch = 0.0
        self.vx_prev, self.acc = 0.0, 0.0
        self.q = {}
        self.pub = {}
        for leg, _, _ in LEGS:
            for j in ('hipx', 'hipy', 'knee', 'wheel'):
                n = '%s_%s_joint' % (leg, j)
                self.pub[n] = self.create_publisher(Float64, '/m20/jcmd/' + n, 10)
        self.body = self.create_publisher(Twist, '/m20/body_cmd', 10)
        self.state = self.create_publisher(String, '/m20/posture_state', 10)
        self.create_subscription(Twist, '/cmd_vel_safe', self.on_cmd, 10)
        self.create_subscription(String, '/m20/posture', self.on_posture, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.dt = 0.05
        self.phase = 0.0
        self.create_timer(self.dt, self.tick)
        self.name = 'stand'
        self.get_logger().info('m20_body ready')

    def on_cmd(self, m):
        self.cmd, self.t_cmd = m, self.get_clock().now().nanoseconds * 1e-9

    def on_posture(self, m):
        k = m.data.strip().lower().replace(' ', '_')
        if k not in POSTURES:
            return
        h, th, ph = POSTURES[k]
        if k in ('stand', 'tall', 'crouch', 'sit', 'level', 'lie_down', 'damping', 'crawl'):
            self.tgt = [h if h is not None else self.tgt[0], th, ph]
        else:
            self.tgt = [self.tgt[0] if self.tgt[0] > 0.5 else 0.5, th if th is not None else self.tgt[1], ph if ph is not None else self.tgt[2]]
            if k in ('head_down', 'head_up'):
                self.tgt[2] = 0.0
            if k in ('lean_left', 'lean_right'):
                self.tgt[1] = 0.0
        self.name = k
        self.get_logger().info('posture -> %s %s' % (k, [round(v, 2) for v in self.tgt]))

    def on_odom(self, m):
        self.z = m.pose.pose.position.z
        self.x, self.y = m.pose.pose.position.x, m.pose.pose.position.y
        q = m.pose.pose.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.roll, self.pitch = quat_rp(m.pose.pose.orientation)

    @staticmethod
    def slew(cur, tgt, step):
        return cur + max(-step, min(step, tgt - cur))

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        fresh = now - self.t_cmd < 0.5 and self.name not in ('lie_down', 'damping') and (self.h > 0.5 or (self.name == 'crawl' and self.h < 0.30))   # official: velocity is used only in RL-control (standing) state
        vx = self.cmd.linear.x if fresh else 0.0
        vy = self.cmd.linear.y if fresh else 0.0
        wz = self.cmd.angular.z if fresh else 0.0
        if self.name == 'crawl':
            vx, vy, wz = max(-0.3, min(0.3, vx)), 0.0, max(-0.4, min(0.4, wz))   # low profile: wheels only, slower
        self.h = self.slew(self.h, self.tgt[0], (0.22 if (self.name == 'crawl' or self.h < 0.45) else 0.09) * self.dt)
        self.th = self.slew(self.th, self.tgt[1], 0.5 * self.dt)
        self.ph = self.slew(self.ph, self.tgt[2], 0.5 * self.dt)
        a = (vx - self.vx_prev) / self.dt
        self.vx_prev = vx
        self.acc += 0.15 * (a - self.acc)
        floor = T.height(self.x, self.y)
        self.th_st = self.slew(getattr(self, 'th_st', 0.0), T.pitch_on_stairs(self.x, self.y, self.yaw), 0.8 * self.dt)
        th = self.th + self.th_st + max(-0.08, min(0.08, 0.12 * self.acc))
        ph = self.ph + max(-0.07, min(0.07, -0.10 * vx * wz))
        sp = math.hypot(vx, vy) + 0.35 * abs(wz)
        walking = T.rough(self.x, self.y) and self.h > 0.5          # legs only on difficult terrain (stairs); wheels everywhere else
        self.amp = self.slew(getattr(self, 'amp', 0.0), 1.0 if walking else 0.0, 1.0 * self.dt)
        self.mode = 'walk' if self.amp > 0.5 else 'wheel'
        if self.amp > 0.02 and sp > 0.03:
            self.phase = (self.phase + self.dt * 2 * math.pi * 0.9) % (2 * math.pi)
        amp = self.amp
        for leg, sx, sy in LEGS:
            lp = self.phase + (0.0 if sx * sy > 0 else math.pi)
            lift = 0.11 * amp * max(0.0, math.sin(lp))
            swing = 0.09 * amp * math.cos(lp)
            hip_h = self.h - sx * HX * math.sin(th) + sy * YW * math.sin(ph)
            D = hip_h / max(0.2, math.cos(th)) - R
            D -= lift
            dx, dz = D * math.sin(th) + swing, D * math.cos(th)
            q1, q2 = leg_ik(math.hypot(dx, dz), math.atan2(dx, dz), sx > 0)
            for n, v in (('hipx', ph), ('hipy', q1), ('knee', q2)):
                self.pub['%s_%s_joint' % (leg, n)].publish(Float64(data=float(v)))
            wv = -(vx - wz * sy * YW) / R * (1.0 - amp)      # wheels roll on flat ground, locked while the legs walk
            self.pub['%s_wheel_joint' % leg].publish(Float64(data=float(wv)))
        b = Twist()
        b.linear.x, b.linear.y, b.angular.z = vx, vy, wz
        b.linear.z = max(-0.35, min(0.35, 3.0 * (self.h + floor - self.z)))
        b.angular.y = max(-0.6, min(0.6, 3.0 * (th - self.pitch)))
        b.angular.x = max(-0.6, min(0.6, 3.0 * (ph - self.roll)))
        self.body.publish(b)
        s = String()
        s.data = '%s %s h=%.2f pitch=%.2f roll=%.2f' % (self.name, getattr(self, 'mode', 'wheel'), self.h, self.pitch, self.roll)
        self.state.publish(s)


def main():
    rclpy.init()
    n = Body()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

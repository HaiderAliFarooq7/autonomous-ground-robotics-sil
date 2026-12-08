#!/usr/bin/env python3
"""DeepRobotics M20 SDK locomotion in the simulator. Same pipeline as the SDK (M20_sdk_deploy):
  stand-up (cubic spline to the 0.48 m stand pose)  ->  RL control (policy.onnx, 50 Hz, 57 observations -> 16 actions)  ->  lie down.
Joint targets go to the in-simulator PD controllers (legs kp 80 / kd 2, wheels kd 0.6) exactly like the SDK sends them to the motors.
in : /cmd_vel_safe (Twist), /m20/posture (String: stand | lie_down | damping), /joint_states, /m20/imu, /odom
out: /m20/jcmd/<joint> (Float64), /m20/posture_state (String)"""
import math
import os

import numpy as np
import onnxruntime as ort
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64, String

ROBOT_ORDER = ['fl_hipx_joint', 'fl_hipy_joint', 'fl_knee_joint', 'fl_wheel_joint', 'fr_hipx_joint', 'fr_hipy_joint', 'fr_knee_joint', 'fr_wheel_joint',
               'hl_hipx_joint', 'hl_hipy_joint', 'hl_knee_joint', 'hl_wheel_joint', 'hr_hipx_joint', 'hr_hipy_joint', 'hr_knee_joint', 'hr_wheel_joint']
POLICY_ORDER = ['fl_hipx_joint', 'fl_hipy_joint', 'fl_knee_joint', 'fr_hipx_joint', 'fr_hipy_joint', 'fr_knee_joint',
                'hl_hipx_joint', 'hl_hipy_joint', 'hl_knee_joint', 'hr_hipx_joint', 'hr_hipy_joint', 'hr_knee_joint',
                'fl_wheel_joint', 'fr_wheel_joint', 'hl_wheel_joint', 'hr_wheel_joint']
DEFAULT_POLICY = np.array([0, -0.3, 0.6, 0, -0.3, 0.6, 0, 0.3, -0.6, 0, 0.3, -0.6, 0, 0, 0, 0], float)
DEFAULT_ROBOT = np.array([0, -0.3, 0.6, 0, 0, -0.3, 0.6, 0, 0, 0.3, -0.6, 0, 0, 0.3, -0.6, 0], float)
ACTION_SCALE = np.array([0.125, 0.25, 0.25, 5] * 4, float)
R2P = [ROBOT_ORDER.index(n) for n in POLICY_ORDER]       # policy slot i reads robot joint R2P[i]
P2R = [POLICY_ORDER.index(n) for n in ROBOT_ORDER]       # robot slot i reads policy action P2R[i]
L1 = L2 = 0.25
LIM = np.array([0.7, 0.5, 0.7])                           # SDK /rl_deploy/cmd_vel limits
# measured open-loop response of policy.onnx in this Gazebo model (command -> achieved), used to invert the feed-forward.
# Turning is ~2.7x too fast (skid-steer wheel contact differs from the SDK MuJoCo model), forward has a dead zone.
CAL_YAW = ([0.0, 0.15, 0.3, 0.5, 0.7], [0.0, 0.41, 0.82, 1.0, 1.15])
CAL_FWD = ([0.0, 0.2, 0.4, 0.6, 0.7], [0.0, 0.08, 0.26, 0.47, 0.57])
CAL_BWD = ([0.0, 0.2, 0.4, 0.6, 0.7], [0.0, 0.09, 0.38, 0.61, 0.7])


def inv(table, v):
    c, a = table
    return math.copysign(float(np.interp(abs(v), a, c)), v)
STAND_H, SIT_H, STAND_T, CMD_TIMEOUT = 0.48, 0.12, 3.0, 0.25


def hipy_knee(h):
    th = -math.acos((L1 * L1 + h * h - L2 * L2) / (2 * h * L1))
    kn = math.pi - math.acos((L1 * L1 + L2 * L2 - h * h) / (2 * L1 * L2))
    return th, kn


def pose_for_height(h):
    th, kn = hipy_knee(h)
    q = np.zeros(16)
    for k, (s) in enumerate((1, 1, -1, -1)):          # fl fr hl hr: rear legs mirror hip-y and knee
        q[4 * k + 1], q[4 * k + 2] = s * th, s * kn
    return q


def spline(p0, v0, p1, t, T):
    """cubic spline between two joint positions with zero end velocities (GetCubicSplinePos in the SDK)"""
    s = min(max(t / T, 0.0), 1.0)
    return p0 + (p1 - p0) * (3 * s * s - 2 * s ** 3)


class Policy(Node):
    def __init__(self):
        super().__init__('m20_policy')
        self.declare_parameter('policy', os.path.expanduser('~/sdk_deploy/src/M20_sdk_deploy/policy/policy.onnx'))
        self.declare_parameter('track', True)        # closed-loop speed tracking + station keeping around the SDK policy
        self.declare_parameter('yaw_gain', 1.0)      # feed-forward scale of the yaw command
        self.track = bool(self.get_parameter('track').value)
        self.yaw_gain = float(self.get_parameter('yaw_gain').value)
        self.vf = np.zeros(3)
        self.hold = None
        self.xy, self.yaw = np.zeros(2), 0.0
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.get_parameter('policy').value, so, providers=['CPUExecutionProvider'])
        self.q = np.zeros(16)
        self.qd = np.zeros(16)
        self.have_js = self.have_imu = False
        self.omega = np.zeros(3)
        self.rot = np.eye(3)
        self.pz = 0.0
        self.vmeas = np.zeros(3)
        self.integ = np.zeros(3)
        self.cmd = np.zeros(3)
        self.t_cmd = -9.0
        self.last_a = np.zeros(16)
        self.state = 'init'
        self.want = 'stand'
        self.t0 = 0.0
        self.q0 = np.zeros(16)
        self.qg = np.zeros(16)
        self.pub = {n: self.create_publisher(Float64, '/m20/jcmd/' + n, 10) for n in ROBOT_ORDER}
        self.pub_state = self.create_publisher(String, '/m20/posture_state', 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        self.create_subscription(Imu, '/m20/imu', self.on_imu, 50)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Twist, '/cmd_vel_safe', self.on_cmd, 10)
        self.create_subscription(String, '/m20/posture', self.on_posture, 10)
        self.create_timer(0.02, self.tick)
        self.cur = self.tgt = self.prev = self.sent = None
        self.tr = 0.0
        self.n = 0
        self.get_logger().info('SDK policy node ready (policy %s)' % self.get_parameter('policy').value)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if not all(n in idx for n in ROBOT_ORDER):
            return
        self.q = np.array([m.position[idx[n]] for n in ROBOT_ORDER])
        self.qd = np.array([m.velocity[idx[n]] if len(m.velocity) > idx[n] else 0.0 for n in ROBOT_ORDER])
        self.have_js = True

    def on_imu(self, m):
        self.omega = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        self.have_imu = True

    def on_odom(self, m):
        q = m.pose.pose.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        self.rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        self.pz = m.pose.pose.position.z
        self.xy = np.array([m.pose.pose.position.x, m.pose.pose.position.y])
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tw = m.twist.twist
        self.vmeas = np.array([tw.linear.x, tw.linear.y, tw.angular.z])

    def on_cmd(self, m):
        self.cmd = np.clip(np.array([m.linear.x, m.linear.y, m.angular.z]), -LIM, LIM)
        self.t_cmd = self.now()

    def on_posture(self, m):
        w = m.data.strip().lower()
        if w in ('stand', 'level', 'tall'):
            self.want = 'stand'
        elif w in ('lie_down', 'sit', 'crouch', 'crawl'):
            self.want = 'lie_down'
        elif w == 'damping':
            self.want = 'damping'

    def send(self, qpos, wheel_vel):
        q = np.array(qpos, dtype=float)
        if self.cur is None:
            self.cur = q.copy()
        self.prev, self.tgt, self.tr = self.cur.copy(), q, self.now()
        for i, n in enumerate(ROBOT_ORDER):
            self.pub[n].publish(Float64(data=float(wheel_vel[i // 4] if i % 4 == 3 else q[i])))
        self.sent = self.cur = q

    def ramp(self):
        # leg targets go out once per policy step, as on the robot: the damping half of the SDK PD is the joint damping
        # in the model, so a step in the target no longer causes a derivative kick and needs no ramp
        if self.tgt is None or self.sent is self.tgt:
            return
        self.sent = self.cur = self.tgt
        for i, n in enumerate(ROBOT_ORDER):
            if i % 4 != 3:
                self.pub[n].publish(Float64(data=float(self.tgt[i])))

    def go(self, state, goal, T):
        self.state, self.t0, self.q0, self.qg, self.T = state, self.now(), self.q.copy(), goal, T

    def observation(self):
        g = self.rot.T @ np.array([0.0, 0.0, -1.0])
        jp = self.q[R2P].copy()
        jp[12:] = 0.0
        jp -= DEFAULT_POLICY
        jv = self.qd[R2P] * 0.05
        cmd = self.cmd if self.now() - self.t_cmd < CMD_TIMEOUT else np.zeros(3)
        if self.track:
            cmd = self.shape(cmd)
        return np.concatenate([self.omega * 0.25, g, cmd, jp, jv, self.last_a]).astype(np.float32)

    def shape(self, cmd):
        """speed tracking around the SDK policy: feed-forward + integral with anti-windup while moving,
        station keeping (hold the stop pose) at zero command, because the policy alone creeps slowly in this simulator"""
        meas = np.array([self.vmeas[0], self.vmeas[1], self.omega[2]])
        self.vf = 0.8 * self.vf + 0.2 * meas
        if np.any(np.abs(cmd) > 0.02):
            self.hold = None
            e = cmd - self.vf
            ki, imax = np.array([0.4, 0.0, 0.3]), np.array([0.2, 0.0, 0.15])
            self.integ = np.clip(self.integ + np.where(np.abs(e) < 0.6, ki * 0.02 * e, 0.0), -imax, imax)
            ff = np.array([inv(CAL_FWD if cmd[0] >= 0 else CAL_BWD, cmd[0]), 0.0, self.yaw_gain * inv(CAL_YAW, cmd[2])])
            pc = ff + self.integ   # the policy does not side-step: vy is not used
        else:
            self.integ *= 0.9
            if self.hold is None:
                self.hold = (self.xy.copy(), self.yaw)
            d = self.hold[0] - self.xy
            c, s_ = math.cos(self.yaw), math.sin(self.yaw)
            ex, ey = c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]
            eyaw = math.atan2(math.sin(self.hold[1] - self.yaw), math.cos(self.hold[1] - self.yaw))
            db = lambda v, b: 0.0 if abs(v) < b else v
            pc = np.array([np.clip(db(0.8 * ex, 0.015), -0.15, 0.15), np.clip(db(0.8 * ey, 0.015), -0.1, 0.1), np.clip(db(1.0 * eyaw, 0.02), -0.2, 0.2)])
        return np.clip(pc, -LIM, LIM)

    def tick(self):
        if not (self.have_js and self.have_imu):
            return
        t = self.now()
        wheels = np.zeros(4)
        if self.state == 'init':
            self.go('standup', pose_for_height(STAND_H), STAND_T)
            self.get_logger().info('stand-up')
        if self.want == 'lie_down' and self.state in ('rl', 'standup'):
            self.go('liedown', pose_for_height(SIT_H), STAND_T)
        elif self.want == 'stand' and self.state in ('liedown', 'hold'):
            if self.rot[2, 2] < 0.6:      # lying on its side or back (> 53 deg): the stand-up sequence would only flail the legs
                if self.n % 100 == 0:
                    self.get_logger().warn('not upright (tilt %.0f deg): staying in damping' % math.degrees(math.acos(max(-1, min(1, self.rot[2, 2])))))
            else:                          # SDK order: fold the legs under the body first, then stand up
                self.go('fold', pose_for_height(SIT_H), 1.5)
        elif self.want == 'damping' and self.state != 'hold':
            self.state, self.qg = 'hold', self.q.copy()
        if self.state in ('standup', 'liedown', 'fold'):
            s = t - self.t0
            qpos = np.array([spline(self.q0[i], 0.0, self.qg[i], s, self.T) for i in range(16)])
            self.send(qpos, wheels)
            if s > self.T + (1.0 if self.state == 'standup' else 0.0):
                if self.state == 'fold':
                    self.go('standup', pose_for_height(STAND_H), STAND_T)
                elif self.state == 'standup':
                    self.state, self.last_a = 'rl', np.zeros(16)
                    self.get_logger().info('RL control')
                else:
                    self.state = 'hold'
                    self.qg = self.q.copy()
        elif self.state == 'rl':
            a = self.sess.run(None, {'obs': self.observation()[None]})[0][0]
            self.last_a = a.astype(float)
            tgt = a[P2R] * ACTION_SCALE + DEFAULT_ROBOT
            self.send(tgt, tgt[3::4])
        elif self.state == 'hold':
            self.send(self.qg, wheels)
        self.n += 1
        if self.n % 25 == 0:
            r = self.rot
            pitch, roll = math.asin(max(-1.0, min(1.0, -r[2, 0]))), math.atan2(r[2, 1], r[2, 2])
            name = {'rl': 'stand', 'standup': 'standing_up', 'fold': 'standing_up', 'liedown': 'lie_down', 'hold': 'damping', 'init': 'stand'}[self.state]
            self.pub_state.publish(String(data='%s rl h=%.2f pitch=%.2f roll=%.2f' % (name, self.pz, pitch, roll)))


def main():
    rclpy.init()
    n = Policy()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

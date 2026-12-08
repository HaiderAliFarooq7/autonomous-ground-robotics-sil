#!/usr/bin/env python3
"""DeepRobotics Lite3 SDK locomotion in the simulator. Same pipeline as the SDK (Lite3_sdk_deploy, lite3_policy_runner.hpp):
  stand-up (0.12 m pre-height, then the 0.30 m stand pose)  ->  RL control (policy.onnx, 50 Hz, 45 observations -> 12 actions)  ->  lie down.
Joint targets go to the in-simulator PD (kp 30 = position controller, kd 1 = joint damping) as the SDK sends them to the motors.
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

ROBOT_ORDER = ['fl_hipx_joint', 'fl_hipy_joint', 'fl_knee_joint', 'fr_hipx_joint', 'fr_hipy_joint', 'fr_knee_joint',
               'hl_hipx_joint', 'hl_hipy_joint', 'hl_knee_joint', 'hr_hipx_joint', 'hr_hipy_joint', 'hr_knee_joint']
POLICY_ORDER = list(ROBOT_ORDER)                           # Lite3 SDK: robot order == policy order
DEFAULT_POLICY = np.array([0.0, -0.8, 1.6] * 4, float)
DEFAULT_ROBOT = DEFAULT_POLICY.copy()
ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4, float)
R2P = [ROBOT_ORDER.index(n) for n in POLICY_ORDER]
P2R = [POLICY_ORDER.index(n) for n in ROBOT_ORDER]
L1, L2 = 0.20, 0.21                                        # Lite3 thigh / shank (lite3_control_parameters.cpp)
LIM = np.array([0.7, 0.5, 0.7])                            # SDK /rl_deploy/cmd_vel limits
# measured open-loop response of the Lite3 policy in this Gazebo model (command -> achieved); identity until calibrated
# open-loop response of the SDK policy (command -> measured speed) in the simulator at the 0.5 ms physics step; it matches the
# SDK's own MuJoCo model (yaw 0.4->0.28 0.7->0.54, fwd 0.4->0.20 0.7->0.50, side 0.5->0.28). The policy has a dead zone below
# ~0.2, so a wanted speed is turned into the command that produces it (tools/cal.py).
CAL_YAW = ([0.0, 0.2, 0.4, 0.7], [0.0, 0.01, 0.27, 0.47])
CAL_FWD = ([0.0, 0.2, 0.4, 0.7], [0.0, 0.04, 0.17, 0.50])
CAL_BWD = ([0.0, 0.2, 0.4, 0.7], [0.0, 0.01, 0.19, 0.49])
CAL_SIDE = ([0.0, 0.2, 0.5], [0.0, 0.04, 0.27])
NJ = 12


def inv(table, v):
    c, a = table
    return math.copysign(float(np.interp(abs(v), a, c)), v)
STAND_H, SIT_H, STAND_T, CMD_TIMEOUT = 0.30, 0.12, 1.5, 0.25   # lite3_control_parameters: stand 0.30, pre 0.12, 1.5 s


def hipy_knee(h):
    th = -math.acos((L1 * L1 + h * h - L2 * L2) / (2 * h * L1))
    kn = math.pi - math.acos((L1 * L1 + L2 * L2 - h * h) / (2 * L1 * L2))
    return th, kn


def pose_for_height(h):
    th, kn = hipy_knee(h)
    q = np.zeros(NJ)
    for k in range(4):                                 # Lite3: all four legs bend the same way (default 0, -0.8, 1.6)
        q[3 * k + 1], q[3 * k + 2] = th, kn
    return q


def spline(p0, v0, p1, t, T):
    """cubic spline between two joint positions with zero end velocities (GetCubicSplinePos in the SDK)"""
    s = min(max(t / T, 0.0), 1.0)
    return p0 + (p1 - p0) * (3 * s * s - 2 * s ** 3)


DBG = bool(os.environ.get('LITE3_DBG'))


class Policy(Node):
    def __init__(self):
        super().__init__('lite3_policy')
        self.declare_parameter('policy', os.path.expanduser('~/lite3_mjcf/policy.onnx'))
        self.declare_parameter('no_rl', False)       # test: stay in the stand pose (PD only)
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
        self.q = np.zeros(NJ)
        self.qd = np.zeros(NJ)
        self.have_js = self.have_imu = False
        self.omega = np.zeros(3)
        self.rot = np.eye(3)
        self.pz = 0.0
        self.vmeas = np.zeros(3)
        self.integ = np.zeros(3)
        self.cmd = np.zeros(3)
        self.t_cmd = -9.0
        self.last_a = np.zeros(NJ)
        self.state = 'init'
        self.want = 'stand'
        self.t0 = 0.0
        self.q0 = np.zeros(NJ)
        self.qg = np.zeros(NJ)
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
        self.n_rl = -999
        self.get_logger().info('Lite3 SDK policy node ready (policy %s)' % self.get_parameter('policy').value)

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
        # body orientation from the 200 Hz IMU (as on the robot), not from /odom: odometry arrives at ~25 Hz with jitter,
        # and a late gravity vector made the walking policy crouch and barely step
        self.omega = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        q = m.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        if abs(w) + abs(x) + abs(y) + abs(z) > 0.5:
            self.rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            self.imu_rot = True
        self.have_imu = True

    def on_odom(self, m):
        q = m.pose.pose.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        if not getattr(self, 'imu_rot', False):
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
            self.pub[n].publish(Float64(data=float(q[i])))
        self.sent = self.cur = q

    def go(self, state, goal, T):
        self.state, self.t0, self.q0, self.qg, self.T = state, self.now(), self.q.copy(), goal, T

    def observation(self):
        g = self.rot.T @ np.array([0.0, 0.0, -1.0])
        jp = self.q[R2P] - DEFAULT_POLICY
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
            ki, imax = np.array([0.4, 0.3, 0.3]), np.array([0.2, 0.1, 0.15])
            self.integ = np.clip(self.integ + np.where(np.abs(e) < 0.6, ki * 0.02 * e, 0.0), -imax, imax)
            ff = np.array([inv(CAL_FWD if cmd[0] >= 0 else CAL_BWD, cmd[0]), inv(CAL_SIDE, cmd[1]), self.yaw_gain * inv(CAL_YAW, cmd[2])])
            pc = ff + self.integ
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
            qpos = np.array([spline(self.q0[i], 0.0, self.qg[i], s, self.T) for i in range(NJ)])
            self.send(qpos, wheels)
            if s > self.T + (0.5 if self.state == 'standup' else 0.0):
                if self.state == 'fold':
                    self.go('standup', pose_for_height(STAND_H), STAND_T)
                elif self.state == 'standup' and self.get_parameter('no_rl').value:
                    self.state = 'hold'
                elif self.state == 'standup':
                    self.state, self.last_a, self.n_rl = 'rl', np.zeros(NJ), self.n
                    self.get_logger().info('RL control')
                else:
                    self.state = 'hold'
                    self.qg = self.q.copy()
        elif self.state == 'rl':
            ob = self.observation()
            a = self.sess.run(None, {'obs': ob[None]})[0][0]
            if DBG and (self.n % 25 == 0 or self.n - self.n_rl < 60):
                with open('/tmp/lite3_obs.log', 'a') as f:
                    f.write('t %.2f z %.3f\n w %s\n g %s\n c %s\n jp %s\n jv %s\n la %s\n a %s\n' % (
                        t, self.pz, *[np.array2string(v, precision=3, suppress_small=True, max_line_width=300)
                                       for v in (ob[0:3], ob[3:6], ob[6:9], ob[9:21], ob[21:33], ob[33:45], a)]))
            self.last_a = a.astype(float)
            tgt = a[P2R] * ACTION_SCALE + DEFAULT_ROBOT
            self.send(tgt, None)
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

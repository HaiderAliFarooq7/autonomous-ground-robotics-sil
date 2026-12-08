#!/usr/bin/env python3
"""Safety supervisor between the command mux and the watchdog (works for both locomotion modes).
Handles the situations the planner does not:
  - fall / large tilt     -> stop, damping, SDK stand-up again (sim only: operator reset after 2 failed tries)
  - obstacle too close    -> blocks motion towards it (reversing / turning away stays allowed)
  - near obstacles/people -> speed limit
  - stuck (commanded but not moving) -> back off and turn, tell the brain to re-plan
  - odometry jump         -> short stop
  - battery (simulated)   -> low: return home, critical: stop
in : /cmd_vel_mux, /odom, /scan, /m20/posture_state      out: /cmd_vel_guarded, /m20/event, /m20/health, /m20/reply"""
import json
import math
import os
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

import terrain as T

PHYS = os.environ.get('M20_PHYSICS') == '1'
LITE3 = os.environ.get('ROBOT', 'lite3') == 'lite3'
BODY_X, BODY_Y = (0.33, 0.20) if LITE3 else (0.46, 0.30)          # half footprint (m)
MODEL, LOW_Z, RESET_Z = ('lite3', 0.17, 0.15) if LITE3 else ('m20', 0.30, 0.22)


class Guardian(Node):
    def __init__(self):
        super().__init__('m20_guardian')
        d = self.declare_parameter
        d('stop_dist', 0.15); d('slow_dist', 0.6); d('slow_speed', 0.25); d('stuck_time', 6.0)
        d('battery_drain', 1.0); d('battery_low', 20.0); d('battery_critical', 8.0); d('sim', True)
        g = lambda k: self.get_parameter(k).value
        self.stop_dist, self.slow_dist, self.slow_speed = float(g('stop_dist')), float(g('slow_dist')), float(g('slow_speed'))
        self.stuck_time = float(g('stuck_time'))
        self.drain, self.bat_low, self.bat_crit = float(g('battery_drain')), float(g('battery_low')), float(g('battery_critical'))
        self.sim = bool(g('sim'))
        self.cmd, self.t_cmd = Twist(), 0.0
        self.pose = None            # x, y, z, yaw, tilt
        self.v = np.zeros(3)
        self.scan = None
        self.posture = 'unknown'     # until the walking policy reports its state: no low-height fall check during start-up
        self.battery = 100.0
        self.bat_state = 'ok'
        self.fall = dict(state='ok', t=0.0, tries=0)
        self.recover = None          # (t_end, Twist) scripted recovery motion
        self.hist = []               # (t, x, y, yaw, commanded)
        self.stucks = []
        self.pause_until = 0.0
        self.last_jump_xy = None
        self.reason = ''
        self.turn_sign, self.turn_t = 0.0, 0.0
        self.create_subscription(Twist, '/cmd_vel_mux', self.on_cmd, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(String, '/m20/posture_state', self.on_posture, 10)
        self.pub = self.create_publisher(Twist, '/cmd_vel_guarded', 10)
        self.pub_ev = self.create_publisher(String, '/m20/event', 10)
        self.pub_health = self.create_publisher(String, '/m20/health', 10)
        self.pub_reply = self.create_publisher(String, '/m20/reply', 10)
        self.pub_posture = self.create_publisher(String, '/m20/posture', 10)
        self.pub_cmd = self.create_publisher(String, '/m20/command', 10)
        self.create_timer(0.05, self.tick)
        self.create_timer(1.0, self.slow_tick)
        self.say('Guardian ready: fall, collision, stuck, odometry and battery checks active.')

    # ---------------------------------------------------------------- inputs
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        self.cmd, self.t_cmd = m, self.now()

    def on_posture(self, m):
        self.posture = m.data.split()[0] if m.data else 'stand'

    def on_scan(self, m):
        r = np.asarray(m.ranges, np.float32)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r)
        self.scan = (r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]))

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (q.x * q.x + q.y * q.y))))
        if self.pose is not None:
            jump = math.hypot(p.x - self.pose[0], p.y - self.pose[1])
            if jump > 0.5:
                self.event('odom_jump', 'Odometry jumped %.2f m: pausing 1 s until the pose settles.' % jump)
                self.pause_until = self.now() + 1.0
        self.pose = (p.x, p.y, p.z, yaw, tilt)
        tw = m.twist.twist
        self.v = np.array([tw.linear.x, tw.linear.y, tw.angular.z])

    # ---------------------------------------------------------------- helpers
    def say(self, t):
        self.get_logger().info(t)
        self.pub_reply.publish(String(data=t))

    def event(self, kind, text=''):
        self.pub_ev.publish(String(data=json.dumps(dict(event=kind, text=text, t=round(self.now(), 2)))))
        if text:
            self.say(text)

    def clearance(self, direction):
        """free distance from the body edge in a 70 deg sector around direction (rad, base frame)"""
        if self.scan is None:
            return 9.0
        x, y = self.scan
        ang = np.arctan2(y, x)
        sel = np.abs(np.arctan2(np.sin(ang - direction), np.cos(ang - direction))) < 0.61
        if not sel.any():
            return 9.0
        # distance from the footprint rectangle instead of the centre
        dx = np.maximum(np.abs(x[sel]) - BODY_X, 0.0)
        dy = np.maximum(np.abs(y[sel]) - BODY_Y, 0.0)
        return float(np.min(np.hypot(dx, dy)))

    def floor_h(self):
        return T.height(self.pose[0], self.pose[1]) if self.pose else 0.0

    # ---------------------------------------------------------------- fall handling
    def check_fall(self, t):
        if self.pose is None:
            return False
        x, y, z, yaw, tilt = self.pose
        low = (z - self.floor_h()) < LOW_Z and self.posture == 'stand' and PHYS
        fallen = tilt > 0.70 or low
        f = self.fall
        if f['state'] == 'ok':
            if fallen:
                f.update(state='fallen', t=t, tries=0)
                self.event('fallen', 'FALL DETECTED (tilt %.0f deg, height %.2f m): stopping and switching the motors to damping.' % (math.degrees(tilt), z))
                self.pub_cmd.publish(String(data='stop'))
                self.pub_posture.publish(String(data='damping'))
            return fallen
        if f['state'] == 'fallen' and t - f['t'] > 2.0:
            severe = tilt > 1.0     # on its side or back: the stand-up sequence cannot right the robot
            if severe or f['tries'] >= 2:
                if self.sim and f.get('resets', 0) < 3:
                    f['resets'] = f.get('resets', 0) + 1
                    self.operator_reset(severe)
                    f.update(state='reset', t=t)
                else:
                    f.update(state='help', t=t)
                    self.event('need_help', 'I cannot get up by myself (tilt %.0f deg). Please put me back on my feet, then say "stand".' % math.degrees(tilt))
            else:
                f['tries'] += 1
                self.say('Recovery attempt %d: SDK stand-up sequence.' % f['tries'])
                self.pub_posture.publish(String(data='stand'))
                f.update(state='standing', t=t)
        elif f['state'] in ('standing', 'reset') and t - f['t'] > 8.0:
            if fallen:
                self.pub_posture.publish(String(data='damping'))
                f.update(state='fallen', t=t)
            else:
                f.update(state='ok', tries=0, resets=0)
                self.event('recovered', 'Recovered: standing again.')
        elif f['state'] == 'help' and not fallen:
            f.update(state='ok', tries=0, resets=0)
            self.event('recovered', 'Upright again: thank you.')
        return f['state'] != 'ok'

    def operator_reset(self, severe=False):
        """simulation only: the equivalent of a person turning the robot back onto its belly; it then stands up with the SDK sequence"""
        x, y, z, yaw, tilt = self.pose
        h = self.floor_h() + RESET_Z
        req = 'name: "' + MODEL + '", position: {x: %.2f, y: %.2f, z: %.2f}, orientation: {z: %.4f, w: %.4f}' % (x, y, h, math.sin(yaw / 2), math.cos(yaw / 2))
        try:
            subprocess.Popen(['gz', 'service', '-s', '/world/fyp_world/set_pose', '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                              '--timeout', '3000', '--req', req], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        self.say(('Lying on my side/back: ' if severe else 'Two stand-up attempts failed: ') +
                 'operator reset (simulation) turns me onto my belly, then the SDK stand-up runs again.')
        self.pub_posture.publish(String(data='damping'))
        self.stand_at = self.now() + 2.0

    # ---------------------------------------------------------------- stuck handling
    def check_stuck(self, t, c):
        if self.pose is None:
            return
        x, y, z, yaw, tilt = self.pose
        commanded = abs(c.linear.x) > 0.08 or abs(c.linear.y) > 0.08 or abs(c.angular.z) > 0.12   # a slow turn that never happens is stuck too 
        commanded = commanded and self.posture == 'stand' and self.fall['state'] == 'ok'   # lying down / standing up: not stuck
        self.hist.append((t, x, y, yaw, commanded))
        self.hist = [h for h in self.hist if t - h[0] < self.stuck_time]
        if self.recover or len(self.hist) < 20 or t - self.hist[0][0] < self.stuck_time * 0.9:
            return
        if not all(h[4] for h in self.hist):
            return
        moved = math.hypot(x - self.hist[0][1], y - self.hist[0][2])
        turned = abs(math.atan2(math.sin(yaw - self.hist[0][3]), math.cos(yaw - self.hist[0][3])))
        if moved < 0.12 and turned < 0.15:
            self.stucks = [s for s in self.stucks if t - s < 60] + [t]
            back_clear, front_clear = self.clearance(math.pi), self.clearance(0.0)
            vx = -0.15 if back_clear > 0.35 else (0.15 if front_clear > 0.35 else 0.0)
            self.recover = [(t + 2.0, vx, 0.0), (t + 3.5, 0.0, 0.5 if self.clearance(math.pi / 2) > self.clearance(-math.pi / 2) else -0.5)]
            self.hist = []
            self.event('stuck', 'STUCK: commanded for %.0f s but moved %.2f m. Backing off and turning, then re-planning (%d in the last minute).'
                       % (self.stuck_time, moved, len(self.stucks)))
            if len(self.stucks) >= 3:
                self.event('stuck_repeated', 'Stuck 3 times in a minute: giving up this goal.')
                self.pub_cmd.publish(String(data='stop'))
                self.stucks = []

    # ---------------------------------------------------------------- main loop
    def tick(self):
        t = self.now()
        if getattr(self, 'stand_at', None) and t > self.stand_at:
            self.stand_at = None
            self.pub_posture.publish(String(data='stand'))
        out = Twist()
        c = self.cmd if t - self.t_cmd < 0.5 else Twist()
        self.reason = ''
        if self.check_fall(t):
            self.reason = 'fall recovery'
        elif t < self.pause_until:
            self.reason = 'odometry settle'
        elif self.recover:
            while self.recover and t > self.recover[0][0]:
                self.recover.pop(0)
            if self.recover:
                out.linear.x, out.angular.z = self.recover[0][1], self.recover[0][2]
                self.reason = 'stuck recovery'
            else:
                self.event('replan', '')
        elif self.bat_state == 'critical':
            self.reason = 'battery critical'
        else:
            out.linear.x, out.linear.y, out.angular.z = c.linear.x, c.linear.y, c.angular.z
            # turn-in-place latch: when the path starts right behind the robot, the follower's heading error jumps between
            # +180 and -180 deg and the turn command flips sign every cycle, so the robot shakes instead of turning
            if abs(out.linear.x) < 0.05 and abs(out.angular.z) > 0.1:
                if self.turn_sign and math.copysign(1, out.angular.z) != self.turn_sign and t - self.turn_t < 1.5:
                    out.angular.z = self.turn_sign * abs(out.angular.z)
                else:
                    self.turn_sign = math.copysign(1, out.angular.z)
                self.turn_t = t
            self.check_stuck(t, c)
            # collision guard: never move towards something closer than stop_dist; slow down near obstacles and people
            v = math.hypot(out.linear.x, out.linear.y)
            special = self.pose and (T.rough(self.pose[0], self.pose[1]) or T.near_gate(self.pose[0], self.pose[1], 1.5)
                                     or self.posture in ('crawl', 'lie_down', 'crouch'))
            if v > 0.02 and not special:   # stairs and the low gate are tight on purpose: the brain drives them slowly itself
                d = math.atan2(out.linear.y, out.linear.x)
                cl = self.clearance(d)
                if cl < self.stop_dist + 0.25 * v:   # last-resort brake; Nav2's costmap keeps the normal distance
                    out.linear.x = out.linear.y = 0.0
                    self.reason = 'obstacle %.2f m' % cl
                elif cl < self.slow_dist and v > self.slow_speed:
                    k = self.slow_speed / v
                    out.linear.x *= k
                    out.linear.y *= k
                    self.reason = 'slow near obstacle %.2f m' % cl
            if self.pose and abs(self.pose[4]) > 0.25 and not T.on_stairs(self.pose[0], self.pose[1]):
                out.linear.x, out.linear.y = 0.5 * out.linear.x, 0.5 * out.linear.y
                self.reason = 'body tilted %.0f deg' % math.degrees(self.pose[4])
        self.pub.publish(out)

    def slow_tick(self):
        speed = float(np.hypot(self.v[0], self.v[1])) if self.pose else 0.0
        # simulated pack: ~2.5 h standing, faster drain when driving (battery_drain scales it for demos)
        self.battery = max(0.0, self.battery - self.drain * (0.011 + 0.03 * speed))
        if self.battery < self.bat_crit and self.bat_state != 'critical':
            self.bat_state = 'critical'
            self.event('battery_critical', 'Battery critical (%.0f%%): stopping here.' % self.battery)
            self.pub_cmd.publish(String(data='stop'))
        elif self.battery < self.bat_low and self.bat_state == 'ok':
            self.bat_state = 'low'
            self.event('battery_low', 'Battery low (%.0f%%): returning home.' % self.battery)
            self.pub_cmd.publish(String(data='go home'))
        p = self.pose
        self.pub_health.publish(String(data=json.dumps(dict(
            battery=round(self.battery, 1), battery_state=self.bat_state, fall=self.fall['state'], guard=self.reason,
            tilt_deg=round(math.degrees(p[4]), 1) if p else None, front_clear=round(self.clearance(0.0), 2), rear_clear=round(self.clearance(math.pi), 2),
            stucks_last_min=len(self.stucks), locomotion=('lite3_sdk_rl' if LITE3 else 'sdk_rl') if PHYS else 'kinematic'))))


def main():
    rclpy.init()
    n = Guardian()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == '__main__':
    main()

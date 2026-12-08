#!/usr/bin/env python3
"""Presentation clips from the running simulation, with several camera positions.
A camera spawned into Gazebo follows the robot (chase / side / front / high / orbit); the robot's own
360 / thermal / YOLO streams are recorded too. Frames are sampled every 0.1 s of SIMULATED time.
Robot replies (/m20/reply) and the operator's typed command are written onto the camera view.
usage: demo_capture2.py OUTDIR scenario [scenario ...]
  orbit:<s>                      robot standing, camera circles it
  nav:<command>:<s>:<cam>        send a command, follow with camera <cam>
  cross:<command>:<s>:<delay>    walk to a goal; after <delay> s a person crosses ~3 m ahead of the robot
  say:<text>:<s>:<cam>           rough operator command (goes through the Qwen planner)
  fall:<s>:<cam>                 knock the robot over and record the recovery"""
import json, math, subprocess, sys, threading, time
import os
import cv2, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from geometry_msgs.msg import Twist

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
W = 'fyp_world'
CAM_SDF = ('<?xml version="1.0"?><sdf version="1.9"><model name="chase_cam"><static>true</static><pose>0 0 2 0 0 0</pose><link name="l">'
           '<sensor name="chase" type="camera"><always_on>1</always_on><update_rate>12</update_rate><topic>chase/image</topic>'
           '<camera><horizontal_fov>1.15</horizontal_fov><image><width>1280</width><height>720</height></image><clip><near>0.05</near><far>60</far></clip></camera>'
           '</sensor></link></model></sdf>')


def gz_req(service, reqtype, req, reptype='gz.msgs.Boolean', timeout=3000):
    return subprocess.run(['gz', 'service', '-s', service, '--reqtype', reqtype, '--reptype', reptype, '--timeout', str(timeout), '--req', req],
                          capture_output=True, text=True)


def set_pose(name, x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    cr, sr, cp, sp, cy, sy = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2), math.cos(yaw / 2), math.sin(yaw / 2)
    qw, qx = cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy
    qy, qz = cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy
    gz_req('/world/%s/set_pose' % W, 'gz.msgs.Pose',
           'name: "%s", position: {x: %.3f, y: %.3f, z: %.3f}, orientation: {w: %.5f, x: %.5f, y: %.5f, z: %.5f}' % (name, x, y, z, qw, qx, qy, qz))


class Cap(Node):
    def __init__(self):
        super().__init__('demo_capture2')
        self.frames, self.t, self.pose, self.replies = {}, None, None, []
        self.create_subscription(Clock, '/clock', lambda m: setattr(self, 't', m.clock.sec + m.clock.nanosec * 1e-9), 50)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(String, '/m20/reply', lambda m: self.replies.append((self.t or 0.0, m.data)), 20)
        self.create_subscription(Image, '/chase/image', lambda m: self.raw('chase', m), qos_profile_sensor_data)
        for k, t in (('pano', '/camera360/annotated/compressed'), ('thermal', '/thermal/compressed'), ('overhead', '/vision/annotated/compressed')):
            self.create_subscription(CompressedImage, t, lambda m, k=k: self.comp(k, m), qos_profile_sensor_data)
        self.cmd = self.create_publisher(String, '/m20/command', 10)
        self.pcmd = self.create_publisher(Twist, '/person/cmd_vel', 10)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = (p.x, p.y, p.z, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def raw(self, k, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        self.frames[k] = cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2BGR) if m.encoding.startswith('rgb') else a[:, :, :3].copy()

    def comp(self, k, m):
        self.frames[k] = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)


rclpy.init(); n = Cap()
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
gz_req('/world/%s/create' % W, 'gz.msgs.EntityFactory', 'sdf: %s' % json.dumps(CAM_SDF))
bridge = subprocess.Popen(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', '/chase/image@sensor_msgs/msg/Image[gz.msgs.Image'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while n.t is None or n.pose is None: time.sleep(0.1)

F = {'on': True, 'mode': 'chase', 'yaw': None, 't0': 0.0, 'operator': None}
CAMS = {  # angle offset from robot heading, distance, height, aim height
    'chase': (math.pi - 0.55, 1.55, 0.75, 0.2),
    'side': (math.pi / 2, 2.1, 0.55, 0.25),
    'front': (0.4, 1.9, 0.6, 0.25),
    'high': (math.pi - 0.25, 3.3, 3.6, 0.0),
}


def follower():
    while F['on']:
        if n.pose and n.t is not None:
            x, y, z, yaw = n.pose
            F['yaw'] = yaw if F['yaw'] is None else F['yaw'] + 0.2 * math.atan2(math.sin(yaw - F['yaw']), math.cos(yaw - F['yaw']))
            if F['mode'] == 'orbit':
                a, d, h, tz = F['yaw'] + 0.45 * (n.t - F['t0']), 1.75, 0.8, 0.25
            else:
                off, d, h, tz = CAMS[F['mode']]
                a = F['yaw'] + off
            cx, cy = x + d * math.cos(a), y + d * math.sin(a)
            set_pose('chase_cam', cx, cy, h, 0.0, math.atan2(h - tz, d), math.atan2(y - cy, x - cx))
        time.sleep(0.1)


threading.Thread(target=follower, daemon=True).start()


def band(img, lines):
    h, w = img.shape[:2]
    y0 = h - 22 - 46 * len(lines)
    ov = img.copy(); cv2.rectangle(ov, (0, y0), (w, h), (40, 20, 26), -1)
    img[:] = cv2.addWeighted(ov, 0.72, img, 0.28, 0)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(img, txt[:95], (28, y0 + 40 + 46 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.95, col, 2, cv2.LINE_AA)


def record(name, T, keys=('chase', 'pano', 'thermal', 'overhead'), action=None, during=None):
    t0 = n.t; nxt = t0; writers = {}; still = {}; n.replies.clear(); F['t0'] = t0
    if action: action()
    while n.t - t0 < T:
        if during: during(n.t - t0)
        if n.t >= nxt:
            nxt += 0.1
            for k in keys:
                f = n.frames.get(k)
                if f is None: continue
                f = f.copy()
                if k in ('chase', 'overhead'):
                    lines = []
                    if F['operator']: lines.append(('Operator: "%s"' % F['operator'], (250, 225, 200)))
                    rec = [r for r in n.replies if n.t - r[0] < 7.0][-2:]
                    for r in rec: lines.append(('Robot: ' + r[1], (120, 255, 255) if 'cross my path' in r[1] else (255, 255, 255)))
                    if lines: band(f, lines)
                if k not in writers:
                    writers[k] = cv2.VideoWriter('%s/%s_%s.avi' % (OUT, name, k), cv2.VideoWriter_fourcc(*'MJPG'), 10, (f.shape[1], f.shape[0]))
                writers[k].write(f)
                if n.t - t0 > T * 0.5 and k not in still: still[k] = f
        time.sleep(0.005)
    for k, w in writers.items():
        w.release()
        if k in still: cv2.imwrite('%s/%s_%s.jpg' % (OUT, name, k), still[k], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('%-12s %.0f s sim, %s, pose %s' % (name, T, sorted(writers), np.round(n.pose, 2).tolist()), flush=True)
    for t, r in n.replies: print('   reply %.1f: %s' % (t - t0, r), flush=True)
    F['operator'] = None


def say(c):
    return lambda: n.cmd.publish(String(data=c))


time.sleep(4)
for sc in sys.argv[2:]:
    p = sc.split(':')
    if p[0] == 'orbit':
        F['mode'] = 'orbit'; time.sleep(0.5)
        record('hero_orbit', float(p[1]), keys=('chase', 'pano', 'thermal'))
    elif p[0] == 'nav':
        F['mode'] = p[3]; time.sleep(0.5)
        F['operator'] = p[1]
        record('nav_%s_%s' % (p[1].split()[-1].replace('-', ''), p[3]), float(p[2]), action=say(p[1]))
    elif p[0] == 'say':
        F['mode'] = p[3]; time.sleep(0.5)
        F['operator'] = p[1]
        record('say_%s' % p[1].split()[-1], float(p[2]), action=say(p[1]))
    elif p[0] == 'fall':
        F['mode'] = p[2]; time.sleep(0.5)
        x, y, z, yaw = n.pose
        record('fall_%s' % p[2], float(p[1]), keys=('chase', 'thermal'), action=lambda: set_pose('lite3', x, y, 0.35, 1.45, 0.0, yaw))
    elif p[0] == 'saycross':
        # saycross:<text>:<s>:<cam>:<delay>  rough command, then a person crosses ahead once the robot is walking straight
        subprocess.run(['pkill', '-f', 'human_sim.py'])
        n.pcmd.publish(Twist()); time.sleep(0.3)
        set_pose('person', -8.0, 5.0, 0.0)
        F['mode'] = p[3]; time.sleep(0.5)
        F['operator'] = p[1]
        S = {'placed': False, 'hist': []}
        delay = float(p[4])

        def during(tr, S=S, delay=delay):
            x, y, z, yaw = n.pose
            S['hist'].append((tr, x, y)); S['hist'] = [h for h in S['hist'] if tr - h[0] < 2.0]
            if not S['placed'] and tr >= delay and len(S['hist']) > 2:
                t0_, x0_, y0_ = S['hist'][0]
                if math.hypot(x - x0_, y - y0_) > 0.45:
                    hd = math.atan2(y - y0_, x - x0_)
                    px = x + 3.6 * math.cos(hd) + 2.4 * math.cos(hd + math.pi / 2)
                    py = y + 3.6 * math.sin(hd) + 2.4 * math.sin(hd + math.pi / 2)
                    set_pose('person', px, py, 0.0, 0.0, 0.0, hd - math.pi / 2)
                    S['placed'] = True; S['t'] = tr
                    print('   person placed at (%.2f, %.2f) t=%.1f, robot (%.2f, %.2f) heading %.2f' % (px, py, tr, x, y, hd), flush=True)
            if S['placed']:
                m = Twist(); m.linear.x = 1.0 if tr - S['t'] < 6.0 else 0.0
                n.pcmd.publish(m)
        record('saycross_%s' % p[3], float(p[2]), action=say(p[1]), during=during)
        n.pcmd.publish(Twist())
    elif p[0] == 'cross':
        subprocess.run(['pkill', '-f', 'human_sim.py'])
        n.pcmd.publish(Twist()); time.sleep(0.3)
        F['mode'] = 'high'; time.sleep(0.5)
        F['operator'] = p[1]
        S = {'placed': False}
        delay = float(p[3])

        def during(tr, S=S, delay=delay):
            if not S['placed'] and tr >= delay:
                x, y, z, yaw = n.pose
                px = x + 3.2 * math.cos(yaw) + 2.6 * math.cos(yaw + math.pi / 2)
                py = y + 3.2 * math.sin(yaw) + 2.6 * math.sin(yaw + math.pi / 2)
                set_pose('person', px, py, 0.0, 0.0, 0.0, yaw - math.pi / 2)
                S['placed'] = True; S['t'] = tr
                print('   person placed at (%.2f, %.2f), robot at (%.2f, %.2f) yaw %.2f' % (px, py, x, y, yaw), flush=True)
            if S['placed']:
                m = Twist(); m.linear.x = 0.9 if tr - S['t'] < 7.5 else 0.0
                n.pcmd.publish(m)
        record('cross', float(p[2]), action=say(p[1]), during=during)
        n.pcmd.publish(Twist())
F['on'] = False; time.sleep(0.3)
bridge.terminate()
subprocess.run(['gz', 'service', '-s', '/world/%s/remove' % W, '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean', '--timeout', '2000',
                '--req', 'name: "chase_cam", type: MODEL'], capture_output=True)
print('done', flush=True)
os._exit(0)

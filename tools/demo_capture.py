#!/usr/bin/env python3
"""Records presentation clips from the running simulation.
A chase camera (spawned into Gazebo) follows the robot; the robot's own 360 / thermal / YOLO streams are recorded too.
Frames are sampled every 0.1 s of SIMULATED time, so clips play at true robot speed.
usage: demo_capture.py OUTDIR scenario [scenario ...]
scenarios: standup | nav:<command>:<sim seconds> | fall | idle:<sim seconds>"""
import json, math, os, subprocess, sys, threading, time
import cv2, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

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
        super().__init__('demo_capture')
        self.frames, self.t, self.pose, self.events = {}, None, None, []
        self.create_subscription(Clock, '/clock', lambda m: setattr(self, 't', m.clock.sec + m.clock.nanosec * 1e-9), 50)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(String, '/m20/event', lambda m: self.events.append(m.data), 20)
        self.create_subscription(Image, '/chase/image', lambda m: self.raw('chase', m), qos_profile_sensor_data)
        self.create_subscription(Image, '/surveillance_camera/image_raw', lambda m: self.raw('overhead', m), qos_profile_sensor_data)
        for k, t in (('pano', '/camera360/annotated/compressed'), ('thermal', '/thermal/compressed'), ('front_ai', '/vision/annotated/compressed')):
            self.create_subscription(CompressedImage, t, lambda m, k=k: self.comp(k, m), qos_profile_sensor_data)
        self.cmd = self.create_publisher(String, '/m20/command', 10)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = (p.x, p.y, p.z, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def raw(self, k, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        self.frames[k] = cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2BGR) if m.encoding.startswith('rgb') else a[:, :, :3].copy()

    def comp(self, k, m):
        self.frames[k] = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)


rclpy.init(); n = Cap()
th = threading.Thread(target=rclpy.spin, args=(n,), daemon=True); th.start()
gz_req('/world/%s/create' % W, 'gz.msgs.EntityFactory', 'sdf: %s' % json.dumps(CAM_SDF))
bridge = subprocess.Popen(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', '/chase/image@sensor_msgs/msg/Image[gz.msgs.Image'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
while n.t is None or n.pose is None: time.sleep(0.1)

follow = {'on': True, 'yaw': None, 'side': 1.0}


def follower():
    while follow['on']:
        if n.pose:
            x, y, z, yaw = n.pose
            fy = follow['yaw'] = yaw if follow['yaw'] is None else follow['yaw'] + 0.25 * math.atan2(math.sin(yaw - follow['yaw']), math.cos(yaw - follow['yaw']))
            a = fy + math.pi - 0.55 * follow['side']        # behind and to the side of the robot
            d, h = 1.55, 0.75
            cx, cy = x + d * math.cos(a), y + d * math.sin(a)
            set_pose('chase_cam', cx, cy, h, 0.0, math.atan2(h - 0.2, d), math.atan2(y - cy, x - cx))
        time.sleep(0.12)


threading.Thread(target=follower, daemon=True).start()


def record(name, T, keys=('chase', 'pano', 'thermal', 'front_ai'), action=None):
    t0 = n.t; nxt = t0; writers = {}; still = {}
    if action: action()
    while n.t - t0 < T:
        if n.t >= nxt:
            nxt += 0.1
            for k in keys:
                f = n.frames.get(k)
                if f is None: continue
                if k not in writers:
                    writers[k] = cv2.VideoWriter('%s/%s_%s.avi' % (OUT, name, k), cv2.VideoWriter_fourcc(*'MJPG'), 10, (f.shape[1], f.shape[0]))
                writers[k].write(f)
                if n.t - t0 > T * 0.6 and k not in still: still[k] = f.copy()
        time.sleep(0.005)
    for k, w in writers.items():
        w.release()
        if k in still: cv2.imwrite('%s/%s_%s.jpg' % (OUT, name, k), still[k], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('%-10s %.0f s sim, %s, pose %s, events %s' % (name, T, sorted(writers), np.round(n.pose, 2).tolist(), n.events[-3:]), flush=True)
    n.events.clear()


def say(c):
    return lambda: n.cmd.publish(String(data=c))


time.sleep(4)
for sc in sys.argv[2:]:
    parts = sc.split(':')
    if parts[0] == 'standup':
        n.cmd.publish(String(data='lie down')); t0 = n.t
        while n.t - t0 < 6: time.sleep(0.1)
        record('standup', 12, action=say('stand up'))
    elif parts[0] == 'nav':
        record('nav_' + parts[1].split()[-1].replace('-', ''), float(parts[2]), action=say(parts[1]))
    elif parts[0] == 'fall':
        x, y, z, yaw = n.pose
        record('fall', 40, action=lambda: set_pose('lite3', x, y, 0.35, 1.45, 0.0, yaw))
    elif parts[0] == 'person':
        x, y, z, yaw = n.pose
        d = float(parts[1]); off = float(parts[3]) if len(parts) > 3 else 0.0
        set_pose('person', x + d * math.cos(yaw + off), y + d * math.sin(yaw + off), 0.0, 0.0, 0.0, yaw + off + math.pi)
        record('person%d' % int(round(math.degrees(off))), float(parts[2]), keys=('chase', 'pano', 'thermal', 'front_ai'))
    elif parts[0] == 'idle':
        record('idle', float(parts[1]), keys=('chase', 'overhead', 'pano', 'thermal', 'front_ai'))
follow['on'] = False; time.sleep(0.3)
bridge.terminate()
subprocess.run(['gz', 'service', '-s', '/world/%s/remove' % W, '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean', '--timeout', '2000',
                '--req', 'name: "chase_cam", type: MODEL'], capture_output=True)
print('done', flush=True)
os._exit(0)

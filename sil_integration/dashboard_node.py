#!/usr/bin/env python3
"""ROS side of the dashboard: gathers topics into dashboard_server.State and serves http://localhost:8080."""
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, LaserScan
from std_msgs.msg import Float32, String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dashboard_server as ds
import ros_img


class Fps:
    def __init__(self):
        self.t = []

    def tick(self):
        now = time.time()
        self.t = [x for x in self.t if now - x < 3.0] + [now]

    def value(self):
        return (len(self.t) - 1) / (self.t[-1] - self.t[0]) if len(self.t) > 2 and self.t[-1] > self.t[0] else 0.0


class Dashboard(Node):
    def __init__(self):
        super().__init__('dashboard')
        d = self.declare_parameter
        d('port', 8080); d('map_yaml', ''); d('loc_file', os.path.expanduser('~/maps/locations.json'))
        d('results_dir', os.path.expanduser('~/sil_integration/results')); d('controller', 'mpc'); d('mirror_dir', ''); d('base_frame', 'base_footprint'); d('m20', False); d('https_port', 8443); d('cert', os.path.expanduser('~/maps/xr_cert.pem')); d('key', os.path.expanduser('~/maps/xr_key.pem'))
        g = lambda k: self.get_parameter(k).value
        self.state = ds.State(g('loc_file'), g('map_yaml'), g('results_dir'))
        self.state.callbacks = dict(goto=self.goto, cmd=self.cmd, teleop=self.teleop, say=self.say)
        self.pub_say = self.create_publisher(String, '/m20/command', 10)
        self.create_subscription(String, '/m20/reply', self.on_reply, 10)
        self.create_subscription(PoseStamped, '/m20/goto', self.on_goal, 10)
        self.pub_m20goto = self.create_publisher(PoseStamped, '/m20/goto', 10)
        self.base = g('base_frame'); self.m20 = bool(g('m20'))
        self.tele = (0.0, 0.0, 0.0, 0.0)
        self.pub_tele = self.create_publisher(Twist, '/cmd_vel_teleop', 10)
        self.mirror = g('mirror_dir')
        self.d = dict(people={}, kpi=dict(goals=0, reached=0), controller=g('controller'), survey=dict(state='idle', idx=0, total=0),
                      det360=[], path=[], scan=[], goal=None, robot=None)
        self.fps = dict(overhead=Fps(), pano=Fps())
        self.last_seen = 0.0
        self.last_jpeg = {}
        self.person_t = {}
        for topic, name in (('/vision/annotated/compressed', 'overhead'), ('/camera360/annotated/compressed', 'pano')):
            self.create_subscription(CompressedImage, topic, lambda m, n=name: self.on_jpeg(n, m), qos_profile_sensor_data)
        self.create_subscription(CompressedImage, '/camera360/compressed', self.on_pano_raw, qos_profile_sensor_data)
        self.create_subscription(CompressedImage, '/thermal/compressed', lambda m: self.state.set_frame('thermal', bytes(m.data)), qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/lidar_map', self.on_map, latched)
        self.create_subscription(String, '/lidar_map/stats', self.on_stats, 10)
        self.create_subscription(String, '/person_activity', self.on_person, 10)
        self.create_subscription(String, '/fyp/detections_360', self.on_det360, 10)
        self.create_subscription(Float32, '/radar/target_range', lambda m: self.d['kpi'].__setitem__('radar_range', m.data), 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.create_subscription(Path, '/smoothed_path', self.on_path, 10)
        self.create_subscription(String, '/tb3_loop/status', self.on_status, 10)
        self.create_subscription(String, '/survey/state', self.on_survey, 10)
        # --- analysis inputs
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.create_subscription(String, '/m20/state', self.on_brain, 10)
        self.health, self.events = {}, []
        self.create_subscription(String, '/m20/health', lambda m: self.health.update(json.loads(m.data)), 10)
        self.create_subscription(String, '/m20/event', self.on_event, 10)
        self.create_subscription(String, '/m20/posture_state', self.on_posture, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Odometry, '/person/odom', self.on_pod, 10)
        self.create_subscription(String, '/m20/ask', lambda m: self.on_ask(m.data), 10)
        self.an = dict(brain={}, loco='wheel', posture='', floor=0, z=0.0, ai='', ai_t=0.0, asked=0, plan=[], pred=[], risk=[], known=0, occ=0, last_level={}, v={})
        self.prev_person = {}
        self.pub_goal = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.pub_survey = self.create_publisher(String, '/survey/cmd', 10)
        self.pub_map = self.create_publisher(String, '/lidar_map/cmd', 10)
        self.tfb = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfb, self)
        self.create_timer(0.2, self.tick)
        self.create_timer(0.05, self.tele_tick)
        self.srv = ds.serve(self.state, int(g('port')), https_port=int(g('https_port')), cert=g('cert'), key=g('key'))
        self.get_logger().info('dashboard on http://localhost:%d' % int(g('port')))
        self.state.event('dashboard started')

    # --- callbacks to the web server
    def goto(self, x, y):
        m = PoseStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(x), float(y)
        m.pose.orientation.w = 1.0
        (self.pub_m20goto if self.m20 else self.pub_goal).publish(m)

    def teleop(self, vx, vy, wz):
        self.tele = (vx, vy, wz, time.time())

    def tele_tick(self):
        vx, vy, wz, t = self.tele
        if time.time() - t < 0.4:
            m = Twist()
            m.linear.x, m.linear.y, m.angular.z = vx, vy, wz
            self.pub_tele.publish(m)

    def say(self, text):
        self.pub_say.publish(String(data=text))

    def cmd(self, c):
        if self.m20:
            mp = dict(survey_start='explore', survey_stop='stop', explore='explore', follow='follow', home='go home', patrol='patrol', stop='stop')
            if c in mp:
                self.pub_say.publish(String(data=mp[c]))
                return ''
        if c == 'survey_start':
            self.pub_survey.publish(String(data='start'))
        elif c == 'survey_stop':
            self.pub_survey.publish(String(data='stop'))
        elif c == 'save_map':
            self.pub_map.publish(String(data='save'))
            return os.path.expanduser('~/maps/room_latest.yaml')
        elif c == 'reset_map':
            self.pub_map.publish(String(data='reset'))
        return ''

    # --- ROS inputs
    def touch(self):
        self.last_seen = time.time()

    def on_jpeg(self, name, m):
        self.touch()
        self.fps[name].tick()
        self.state.set_frame(name, bytes(m.data))

    def on_img(self, name, m, min_dt):
        now = time.time()
        if now - self.last_jpeg.get(name, 0) < min_dt:
            return
        self.last_jpeg[name] = now
        ok, buf = cv2.imencode('.jpg', ros_img.to_bgr(m), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            self.state.set_frame(name, buf.tobytes())

    def on_pano_raw(self, m):
        self.fps['pano'].tick()
        self.state.set_frame('pano_raw', bytes(m.data))

    def on_scan(self, m):
        self.touch()
        try:
            t = self.tfb.lookup_transform('odom', m.header.frame_id, m.header.stamp, timeout=rclpy.duration.Duration(seconds=0.05))
        except Exception:
            return
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        r = np.asarray(m.ranges, np.float32)
        a = yaw + m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min) & (r < m.range_max * 0.99)
        px = t.transform.translation.x + r[ok] * np.cos(a[ok])
        py = t.transform.translation.y + r[ok] * np.sin(a[ok])
        self.d['scan'] = [[round(float(x), 2), round(float(y), 2)] for x, y in zip(px[::2], py[::2])]

    def on_map(self, m):
        g = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        self.state.set_lidar(g, m.info.resolution, m.info.origin.position.x, m.info.origin.position.y)
        self.an['known'] = int((g >= 0).sum()); self.an['occ'] = int((g >= 50).sum()); self.an['cells'] = int(g.size)

    def on_stats(self, m):
        try:
            self.d['kpi'].update(json.loads(m.data))
        except Exception:
            pass

    def on_person(self, m):
        try:
            i, st, x, y, v = m.data.split(',')
            self.d['people'][int(i)] = dict(id=int(i), state=st, x=float(x), y=float(y), speed=float(v))
            self.person_t[int(i)] = time.time()
        except Exception:
            pass

    def on_det360(self, m):
        try:
            self.d['det360'] = json.loads(m.data)
        except Exception:
            pass

    def on_goal(self, m):
        self.d['goal'] = dict(x=m.pose.position.x, y=m.pose.position.y)
        self.d['kpi']['goals'] = self.d['kpi'].get('goals', 0) + 1
        self.state.event('goal (%.2f, %.2f)' % (m.pose.position.x, m.pose.position.y))

    def on_path(self, m):
        self.d['path'] = [[round(p.pose.position.x, 2), round(p.pose.position.y, 2)] for p in m.poses]

    # --- analysis
    def on_reply(self, m):
        self.state.event('robot: ' + m.data)
        self.an['ai'] = m.data
        self.an['ai_t'] = time.time()

    def on_plan(self, m):
        self.an['plan'] = [(p.pose.position.x, p.pose.position.y) for p in m.poses][::3]

    def on_event(self, m):
        try:
            e = json.loads(m.data)
            if e.get('text'):
                self.events = (self.events + [dict(t=time.strftime('%H:%M:%S'), event=e['event'], text=e['text'])])[-8:]
        except Exception:
            pass

    def on_brain(self, m):
        try:
            self.an['brain'] = json.loads(m.data)
        except Exception:
            pass

    def on_posture(self, m):
        try:
            parts = m.data.split()
            self.an['posture'] = m.data
            self.an['loco'] = parts[1] if len(parts) > 1 else 'wheel'
        except Exception:
            pass

    def on_odom(self, m):
        z = m.pose.pose.position.z
        self.an['z'] = z
        self.an['floor'] = 1 if z > 1.4 else (0 if z < 0.75 else self.an['floor'])
        self.an['vr'] = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)

    def on_pod(self, m):
        x, y = m.pose.pose.position.x, m.pose.pose.position.y
        t = time.time()
        pv = self.prev_person.get(0)
        vx, vy = self.an['v'].get(0, (0.0, 0.0))
        if pv and t - pv[2] > 0.05:
            nvx, nvy = (x - pv[0]) / (t - pv[2]), (y - pv[1]) / (t - pv[2])
            vx, vy = 0.6 * vx + 0.4 * nvx, 0.6 * vy + 0.4 * nvy
            self.an['v'][0] = (vx, vy)
        self.prev_person[0] = (x, y, t)
        self.person_truth = (x, y, vx, vy, t)

    def on_ask(self, text):
        self.an['asked'] += 1
        self.state.event('AI asked: ' + text[:80])

    def analyse(self, now):
        a = self.an
        r = self.d.get('robot')
        a['risk'], a['pred'] = [], []
        if not r:
            return
        rx, ry, ryaw = r['x'], r['y'], r['yaw']
        plan = [p for p in a['plan']]
        if not plan and self.d.get('path'):
            plan = [tuple(p) for p in self.d['path']][::2]
        # keep the part of the plan ahead of the robot (first 8 m)
        ahead, acc, last = [], 0.0, (rx, ry)
        for p in plan:
            acc += math.hypot(p[0] - last[0], p[1] - last[1]); last = p
            if acc > 8.0:
                break
            ahead.append(p)
        people = []
        tr = getattr(self, 'person_truth', None)
        if tr and now - tr[4] < 1.5:
            people.append((0, 'SIM', tr[0], tr[1], tr[2], tr[3]))
        for p in self.d['people'].values():
            if not tr or math.hypot(p['x'] - tr[0], p['y'] - tr[1]) > 1.0:
                people.append((p['id'] + 100, p['state'], p['x'], p['y'], 0.0, 0.0))
        for pid, st, px, py, vx, vy in people:
            dist = math.hypot(px - rx, py - ry)
            brg = math.degrees(math.atan2(py - ry, px - rx) - ryaw)
            brg = (brg + 180) % 360 - 180
            speed = math.hypot(vx, vy)
            track = [[round(px + vx * t, 2), round(py + vy * t, 2)] for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)] if speed > 0.15 else []
            if pid == 0:
                a['pred'] = track
            dmin, tmin = 99.0, None
            for k, t in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)):
                qx, qy = px + vx * t, py + vy * t
                for p in ahead:
                    d = math.hypot(qx - p[0], qy - p[1])
                    if d < dmin:
                        dmin, tmin = d, t
            closing = ((rx - px) * vx + (ry - py) * vy) / max(dist, 0.1)
            in_cone = abs(brg) < 50 and dist < 4.0
            if dist < 1.0 or (dmin < 0.6 and tmin is not None and tmin < 2.5 and dist < 4.0):
                lvl, act = 'COLLISION RISK', 'Stop and wait. If still blocked after 3 s the person steps back or the robot replans around.'
            elif dmin < 0.9 and dist < 6.0:
                lvl, act = 'IN MY PATH', 'Slow down, Nav2 replans around the predicted track.'
            elif in_cone or dist < 2.5:
                lvl, act = 'NEAR', 'Keep going but watch.'
            else:
                lvl, act = 'CLEAR', 'No action needed.'
            a['risk'].append(dict(id=pid, src=st, x=round(px, 2), y=round(py, 2), dist=round(dist, 2), bearing=round(brg),
                                  speed=round(speed, 2), closing=round(closing, 2), path_gap=None if dmin > 50 else round(dmin, 2),
                                  eta=tmin, level=lvl, action=act))
            if a['last_level'].get(pid) != lvl:
                a['last_level'][pid] = lvl
                if lvl != 'CLEAR':
                    self.state.event('analysis: person %s is %s (%.1f m, %d deg)' % ('P%d' % pid, lvl, dist, brg))

    def on_status(self, m):
        try:
            st, err, secs = m.data.split(',')
            if st == 'done':
                self.d['kpi']['reached'] = self.d['kpi'].get('reached', 0) + 1
            self.d['kpi'].update(last_error=float(err), last_time=float(secs))
            self.state.event('%s: error %.2f m in %.1f s' % (st, float(err), float(secs)))
        except Exception:
            pass

    def on_survey(self, m):
        try:
            self.d['survey'] = json.loads(m.data)
        except Exception:
            pass

    def tick(self):
        try:
            t = self.tfb.lookup_transform('map', self.base, rclpy.time.Time())
            q = t.transform.rotation
            self.d['robot'] = dict(x=t.transform.translation.x, y=t.transform.translation.y,
                                   yaw=math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
            self.touch()
        except Exception:
            pass
        now = time.time()
        for i in [i for i, t0 in self.person_t.items() if now - t0 > 2.0]:
            self.d['people'].pop(i, None)
            self.person_t.pop(i, None)
        self.d['kpi']['fps_overhead'] = self.fps['overhead'].value()
        self.d['kpi']['fps_pano'] = self.fps['pano'].value()
        self.analyse(now)
        a = self.an
        b = a['brain']
        out = dict(self.d)
        out['analysis'] = dict(
            mode=b.get('mode', '–'), busy=b.get('busy'), goal=b.get('goal'), loco=a['loco'], posture=a['posture'], floor=a['floor'], z=round(a['z'], 2),
            speed=round(a.get('vr', 0.0), 2), plan=[[round(p[0], 2), round(p[1], 2)] for p in a['plan']], pred=a['pred'], risk=a['risk'],
            known=a['known'], occ=a['occ'], cells=a.get('cells', 0), asked=a['asked'], ai_reply=a['ai'])
        out['people'] = list(self.d['people'].values())
        out['health'] = dict(self.health)
        out['guard_events'] = list(self.events)
        out['alive'] = now - self.last_seen < 3.0
        self.state.data = out
        if self.mirror:
            self.copy_locations()

    def copy_locations(self):
        try:
            if os.path.exists(self.state.loc_file) and os.path.isdir(self.mirror):
                shutil.copy(self.state.loc_file, os.path.join(self.mirror, 'locations.json'))
        except Exception:
            pass


def main():
    rclpy.init()
    n = Dashboard()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

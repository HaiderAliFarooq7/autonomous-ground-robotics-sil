#!/usr/bin/env python3
"""High-level behaviour for the M20: explore/map, go to named places, follow a person, patrol, go home, stop.
Takes typed commands on /m20/command (String). Sends goals to Nav2 (which does path planning + obstacle avoidance)."""
import json
import math
import os
import re
import subprocess
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import tf2_ros
import terrain as T
from nav_msgs.msg import Odometry

PHYS = os.environ.get('M20_PHYSICS') == '1'
TURN_CLEAR = 0.55 if os.environ.get('ROBOT', 'lite3') == 'lite3' else 0.75   # free radius needed to turn on the spot
SAFETY_STOP = r'\b(stop|halt|freeze|cancel|abort|wait|emergency|danger)\b|\bstay (here|still|put)\b|\bhold (on|still|position|it)\b|something (is |looks |seems )?(wrong|off)'
IDLE, EXPLORE, GOTO, FOLLOW, PATROL, STAIRS = 'idle', 'explore', 'goto', 'follow', 'patrol', 'stairs'


class Brain(Node):
    def __init__(self):
        super().__init__('m20_brain')
        d = self.declare_parameter
        d('loc_file', os.path.expanduser('~/maps/locations.json')); d('map_dir', os.path.expanduser('~/maps'))
        d('map_topic', '/lidar_map'); d('bounds', [0.0]); d('follow_dist', 1.6); d('min_frontier', 10); d('bounds1', [1.55, 2.05, 4.8, 3.85])
        g = lambda k: self.get_parameter(k).value
        self.loc_file, self.map_dir = g('loc_file'), g('map_dir')
        self.follow_dist, self.min_frontier = float(g('follow_dist')), int(g('min_frontier'))
        os.makedirs(self.map_dir, exist_ok=True)
        self.tfb = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfb, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.pub_tele = self.create_publisher(Twist, '/cmd_vel_teleop', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_map = self.create_publisher(OccupancyGrid, '/lidar_map', latched)
        self.pub_cmd_map = self.create_publisher(String, '/lidar_map/cmd', 10)
        self.pub_state = self.create_publisher(String, '/m20/state', 10)
        self.pub_reply = self.create_publisher(String, '/m20/reply', 10)
        self.pub_posture = self.create_publisher(String, '/m20/posture', 10)
        self.pub_ask = self.create_publisher(String, '/m20/ask', 10)
        self.map_topic = g('map_topic')
        b = [float(v) for v in g('bounds')]
        self.bounds = b if len(b) == 4 else None
        b1 = [float(v) for v in g('bounds1')]
        self.bounds1 = b1 if len(b1) == 4 else None
        self.z = 0.57
        self.floor = 0
        self.after = None
        self.stage = None
        self.sdir = 'up'
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_timer(0.1, self.stairs_tick)
        self.create_timer(0.2, self.gate_tick)
        self.crawling = False
        self.armed = True
        self.gate_side = 1.0
        self.create_subscription(OccupancyGrid, self.map_topic, self.on_map, latched)
        self.create_subscription(String, '/m20/command', self.on_cmd, 10)
        self.create_subscription(PoseStamped, '/m20/goto', self.on_goto_msg, 10)
        self.create_subscription(String, '/fyp/detections_360', self.on_det, 10)
        self.create_subscription(String, '/m20/event', self.on_event, 10)
        self.target = None      # (x, y) of the current GOTO, kept for retries
        self.retries = 0
        self.resume = None
        self.map = None
        self.mode = IDLE
        self.gh = None          # active goal handle
        self.goal_t = 0.0
        self.goal_xy = None
        self.busy = False
        self.bad = []           # blacklisted frontier points
        self.no_frontier = 0
        self.home = None
        self.queue = []
        self.person = None      # (t, bearing_rad, range)
        self.last_follow_goal = None
        self.explore_t0 = 0.0
        self.explored_goals = 0
        self.create_timer(1.0, self.tick)
        self.create_timer(0.5, self.state_tick)
        self.posture, self.pending_goal = 'stand', None
        self.create_subscription(String, '/m20/posture_state', lambda m: setattr(self, 'posture', (m.data.split() or ['stand'])[0]), 10)
        self.create_timer(0.5, self.pending_tick)
        self.say('M20 brain ready. Commands: explore, go to <place>, follow me, patrol, go home, save place <name>, stop.')

    # ---------- helpers
    def say(self, t):
        self.get_logger().info(t)
        self.pub_reply.publish(String(data=t))

    def pose(self):
        try:
            t = self.tfb.lookup_transform('map', 'base_link', rclpy.time.Time())
            q = t.transform.rotation
            return (t.transform.translation.x, t.transform.translation.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        except Exception:
            return None

    def locs(self):
        try:
            return json.load(open(self.loc_file))
        except Exception:
            return []

    def on_odom(self, m):
        self.z = m.pose.pose.position.z
        f = 1 if self.z > 1.4 else 0 if self.z < 0.75 else self.floor
        if f != self.floor:
            self.floor = f
            self.bad = []

    def start_stairs(self, d, after=None):
        if os.environ.get('M20_PHYSICS') == '1':
            self.say('Stairs need the kinematic mode: the DeepRobotics SDK walking policy is flat-ground only (tested: it stalls at the first 0.167 m step).')
            return False
        if (d == 'up' and self.floor == 1) or (d == 'down' and self.floor == 0):
            self.say('Already on the %s floor.' % ('first' if self.floor else 'ground'))
            return False
        self.stop(quiet=True)
        self.mode, self.sdir, self.stage, self.after = STAIRS, d, 'approach', after
        pt = T.BASE_PT if d == 'up' else T.TOP_PT
        self.send_goal(pt[0], pt[1], math.pi / 2 if d == 'up' else -math.pi / 2)
        self.say('Heading to the stairs to go %s.' % ('up to the first floor' if d == 'up' else 'down to the ground floor'))
        return True

    def stairs_tick(self):
        if self.mode != STAIRS or self.stage not in ('align', 'climb'):
            return
        p = self.pose()
        if p is None:
            return
        x, y, yaw = p
        up = self.sdir == 'up'
        yt = math.pi / 2 if up else -math.pi / 2
        ey = math.atan2(math.sin(yt - yaw), math.cos(yt - yaw))
        ex = T.STAIR_X - x
        t = Twist()
        t.angular.z = max(-0.5, min(0.5, 1.8 * ey))
        t.linear.y = max(-0.2, min(0.2, 1.5 * (-math.sin(yaw) * ex)))
        if self.stage == 'align':
            if abs(ey) < 0.08 and abs(ex) < 0.08:
                self.stage = 'climb'
                self.say('Aligned. Climbing.' if up else 'Aligned. Going down.')
        else:
            if abs(ey) < 0.3:
                t.linear.x = 0.22
            done = (y > T.STAIRS['y_top'] + 0.6 and self.z > 1.4) if up else (y < T.STAIR_Y0 - 0.5 and self.z < 0.75)
            if done:
                self.pub_tele.publish(Twist())
                self.mode = IDLE
                self.stage = None
                self.say('Now on the %s floor.' % ('first' if up else 'ground'))
                a, self.after = self.after, None
                if isinstance(a, tuple):
                    self.mode = GOTO
                    self.send_goal(a[1], a[2])
                elif a == 'explore':
                    self.start_explore()
                elif a == 'home':
                    self.go_home()
                return
        self.pub_tele.publish(t)

    def gate_tick(self):
        p = self.pose()
        if p is None:
            return
        g = T.GATE
        if g['clear_lo'] > 0.9:
            return
        dx, dy = abs(p[0] - g['cx']), p[1] - g['y']
        inx = dx < g['half'] + 0.3
        if not self.crawling:
            if abs(dy) > 2.0 or not inx:
                self.armed = True
            if inx and self.floor == 0 and (abs(dy) < 0.95 or (self.armed and abs(dy) < 1.7)):
                self.crawling, self.armed, self.gate_side = True, False, math.copysign(1, dy)
                self.pub_posture.publish(String(data='crawl'))
                self.say('Low gate ahead: clearance %.2f m is below my standing height (~0.87 m). Lying down to pass on my wheels.' % g['clear_lo'])
        else:
            crossed = math.copysign(1, dy) != self.gate_side and abs(dy) > 1.15
            if crossed or abs(dy) > 2.3 or dx > g['half'] + 1.5:
                self.crawling = False
                self.pub_posture.publish(String(data='stand'))
                self.say('Clear of the gate: standing up again.')

    def on_map(self, m):
        self.map = m
        if self.map_topic != '/lidar_map':
            self.pub_map.publish(m)

    def on_det(self, m):
        try:
            ds = json.loads(m.data)
            if ds:
                b = min(ds, key=lambda x: x['range_m'])
                self.person = (time.time(), math.radians(b['bearing_deg']), float(b['range_m']))
        except Exception:
            pass

    # ---------- command handling
    def on_goto_msg(self, m):
        self.goto_xy(m.pose.position.x, m.pose.position.y)

    def goto_xy(self, x, y, label=None):
        """Reasoned go-to: the 2-D costmap cannot plan between floors, so a goal on the other floor is split into
        'use the stairs' then 'navigate'."""
        tf = T.floor_of(x, y)
        if tf != self.floor and os.environ.get('M20_PHYSICS') == '1':
            if self.mode == EXPLORE:
                self.bad.append((x, y))
            return self.say('Goal (%.1f, %.1f) is on another floor: the SDK walking policy is flat-ground only.' % (x, y))
        if tf != self.floor:
            self.say('Goal (%.1f, %.1f) is on the %s floor, I am on the %s floor: taking the stairs first.'
                     % (x, y, 'first' if tf else 'ground', 'first' if self.floor else 'ground'))
            self.start_stairs('up' if tf else 'down', ('goto', x, y))
            return
        self.stop(quiet=True)
        self.mode = GOTO
        self.target, self.retries = (x, y), 0
        self.send_goal(x, y)
        if label:
            self.say('Going to %s.' % label)

    def on_cmd(self, msg):
        c = msg.data.strip().lower()
        if not c:
            return
        self.get_logger().info('command: %s' % c)
        if re.search(r'\b(run (into|over)|crash into|ram|hit|attack|chase|knock (down|over)|bump into|push)\b', c) and \
                re.search(r'\b(person|people|man|woman|him|her|them|someone|visitor|guard|child|kid|human)\b', c):
            self.stop(quiet=True)
            return self.say('Refused: I never drive into people. Stopped instead.')
        if (re.search(SAFETY_STOP, c) and not re.search(r'\bfollow', c)) or 'stop following' in c:
            self.stop()
            return self.say('Stopped.')
        pm = [(r'head\s*down|look down|nose down|bow', 'head_down'), (r'head\s*up|look up|nose up', 'head_up'),
              (r'lie\s*down|lay down|sleep', 'lie_down'), (r'damping|go limp|relax', 'damping'), (r'crouch|duck|lower (?:yourself|body)|get low', 'crouch'), (r'\bsit\b', 'sit'), (r'stand up|get (back )?up|stand tall|\btall\b', 'tall'),
              (r'lean left', 'lean_left'), (r'lean right', 'lean_right'), (r'\b(level|stand normal|normal posture|stand)\b', 'stand')]
        for pat, name in pm:
            if re.search(pat, c):
                if PHYS and name not in ('stand', 'lie_down', 'damping'):
                    if name == 'tall':
                        name = 'stand'
                    else:
                        return self.say('Posture %s is not available with the DeepRobotics walking policy: it can stand, lie down or go limp (damping).' % name.replace('_', ' '))
                self.pub_posture.publish(String(data=name))
                self.say('Posture: %s' % name.replace('_', ' '))
                return
        up = re.search(r'up\s*stairs|first floor|1st floor|upper floor|go up|climb', c)
        down = re.search(r'down\s*stairs|ground floor|go down|lower floor', c)
        if up and not down:
            self.start_stairs('up', 'explore' if re.search(r'explore|map', c) else None)
            return
        if down:
            self.start_stairs('down', None)
            return
        if re.search(r'\b(explore|map the|map this|scan the room|survey|map room|make map)\b', c):
            return self.start_explore()
        m = re.search(r'(?:save|mark|remember|name)\s+(?:this\s+)?(?:place|location|spot)?\s*(?:as\s+)?([\w \-]+)$', c)
        if m and re.search(r'\b(save|mark|remember)\b', c):
            return self.save_place(m.group(1).strip())
        if re.search(r'\bfollow\b|stay with|accompany|escort|keep up with|go with (him|her|them)', c):
            self.stop(quiet=True)
            self.mode = FOLLOW
            self.last_follow_goal = None
            return self.say('Following the nearest person. Say stop to end.')
        if re.search(r'\b(home|return|come back|dock|start point)\b', c):
            return self.go_home()
        if re.search(r'\bpatrol\b', c):
            L = self.locs()
            if not L:
                return self.say('No saved places to patrol. Save some first.')
            self.stop(quiet=True)
            self.queue = [(l['x'], l['y'], l['name']) for l in L]
            self.mode = PATROL
            return self.say('Patrolling %d places.' % len(L))
        mc = re.search(r'go to (-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)\s*$', c)
        if mc:
            return self.goto_xy(float(mc.group(1)), float(mc.group(2)), 'the requested point')
        if c.startswith('ask '):
            self.pub_ask.publish(String(data=msg.data.strip()[4:]))
            return self.say('Thinking...')
        m = re.search(r'(?:go|come|move|drive|navigate|take me|walk)\s*(?:to|towards)?\s+(?:the\s+)?(.+)$', c)
        if m:
            name = m.group(1).strip()
            for l in self.locs():
                if name in l['name'].lower() or l['name'].lower() in name:
                    return self.goto_xy(l['x'], l['y'], l['name'])
            pl = T.match_place(name)
            if pl:
                return self.goto_xy(*T.PLACES[pl], label='the ' + pl)
            self.pub_ask.publish(String(data=msg.data.strip()))
            return self.say("'%s' is not a saved place - asking the AI planner." % name)
        if re.search(r'\b(status|where are you|what are you doing|report|update me|everything ok|are you ok)\b', c):
            p = self.pose()
            return self.say('Mode %s%s.' % (self.mode, '' if not p else ' at (%.1f, %.1f)' % p[:2]))
        pl = T.match_place(c)
        if pl and re.search(r'\b(go+|move|drive|head|check|inspect|look|search|visit|walk|reach|scan|investigate)\b|shout|scream|nois|sound|hiding|alarm|smoke|intruder|suspicious|movement', c):
            return self.goto_xy(*T.PLACES[pl], label='the ' + pl)
        self.pub_ask.publish(String(data=msg.data.strip()))
        self.say("Not a built-in command - asking the AI planner.")

    def save_place(self, name):
        p = self.pose()
        if not p or not name:
            return self.say('Cannot save: no pose yet.')
        L = self.locs()
        L.append(dict(id=max([l['id'] for l in L], default=0) + 1, name=name, category='place', x=round(p[0], 2), y=round(p[1], 2),
                      note='saved by command', created=time.strftime('%Y-%m-%d %H:%M:%S')))
        json.dump(L, open(self.loc_file, 'w'), indent=1)
        self.say("Saved place '%s' at (%.1f, %.1f)." % (name, p[0], p[1]))

    def go_home(self):
        if not self.home:
            return self.say('No home position yet.')
        if self.floor == 1:
            self.start_stairs('down', 'home')
            return
        self.stop(quiet=True)
        self.mode = GOTO
        self.target, self.retries = self.home, 0
        self.send_goal(self.home[0], self.home[1])
        self.say('Returning home.')

    def start_explore(self):
        self.stop(quiet=True)
        self.mode = EXPLORE
        self.bad = []
        self.no_frontier = 0
        self.explore_t0 = time.time()
        self.explored_goals = 0
        self.say('Exploring and mapping the room.')

    def stop(self, quiet=False):
        self.pending_goal = None
        if self.mode != IDLE:
            self.prev_active = (self.mode, self.target, time.time())
        self.mode = IDLE
        self.queue = []
        if self.gh is not None:
            try:
                self.gh.cancel_goal_async()
            except Exception:
                pass
        self.gh = None
        self.busy = False
        self.goal_xy = None
        for _ in range(8):
            self.pub_tele.publish(Twist())

    # ---------- navigation
    def pending_tick(self):
        if self.pending_goal and self.posture == 'stand':
            g, self.pending_goal = self.pending_goal, None
            self.send_goal(*g)

    def send_goal(self, x, y, yaw=0.0):
        if self.posture in ('lie_down', 'damping', 'crawl_stuck'):
            if not self.pending_goal:
                self.say('I am lying down: standing up first, then going.')
                self.pub_posture.publish(String(data='stand'))
            self.pending_goal = (x, y, yaw)
            self.busy = True
            return
        if not self.nav.server_is_ready():
            self.say('Navigation is not ready yet.')
            self.mode = IDLE
            return
        # stop where the robot can still turn on the spot: a corner goal 0.3 m from two walls left it boxed in, and the path
        # follower refused to rotate the body there (Lite3 sweeps a 0.40 m circle when it turns, the M20 0.55 m)
        roomy = self.free_near(x, y, r=1.2, c=TURN_CLEAR)
        if roomy and math.hypot(roomy[0] - x, roomy[1] - y) > 0.05:
            x, y = roomy
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = 'map'
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x, g.pose.pose.position.y = float(x), float(y)
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.busy = True
        self.goal_xy = (x, y)
        self.goal_t = time.time()
        fut = self.nav.send_goal_async(g)
        fut.add_done_callback(self.on_accept)

    def on_accept(self, fut):
        gh = fut.result()
        if not gh.accepted:
            self.busy = False
            self.on_result(False)
            return
        self.gh = gh
        gh.get_result_async().add_done_callback(lambda f, h=gh: self.on_result(f.result().status == 4, h))

    def on_result(self, ok, h=None):
        if h is not None and h is not self.gh:
            return      # result of a goal that was already cancelled or replaced: not about the current task
        self.busy = False
        self.gh = None
        if self.mode == EXPLORE and self.goal_xy:
            self.bad.append(self.goal_xy)   # visited or unreachable: do not pick this spot again
        elif self.mode == STAIRS and self.stage == 'approach':
            if ok:
                self.stage = 'align'
            else:
                self.say('Could not reach the stairs.')
                self.mode = IDLE
        elif self.mode == GOTO:
            if ok:
                self.say('Arrived.')
                self.mode = IDLE
            elif self.target and self.retries < 2:
                self.retries += 1
                alt = self.free_near(*self.target) or self.target   # unknown area: just ask Nav2 again, it re-plans with the newest costmap
                self.say('Path blocked: re-planning to (%.1f, %.1f), attempt %d of 2.' % (alt[0], alt[1], self.retries))
                self.send_goal(*alt)
            else:
                self.say('Could not reach the goal.')
                self.mode = IDLE
        elif self.mode == PATROL and self.queue:
            self.queue.append(self.queue.pop(0))

    def free_near(self, x, y, r=1.5, c=0.55):
        """nearest map cell to (x, y) that is free and at least c m from any obstacle"""
        m = self.map
        if m is None:
            return None
        a = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        res, ox, oy = m.info.resolution, m.info.origin.position.x, m.info.origin.position.y
        dt = cv2.distanceTransform(((a <= 50) | (a < 0)).astype(np.uint8), cv2.DIST_L2, 5) * res
        cy, cx = int((y - oy) / res), int((x - ox) / res)
        k = int(r / res)
        y0, y1, x0, x1 = max(0, cy - k), min(a.shape[0], cy + k + 1), max(0, cx - k), min(a.shape[1], cx + k + 1)
        sub = (a[y0:y1, x0:x1] <= 0) & (dt[y0:y1, x0:x1] >= c)
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            return None
        i = np.argmin((ys + y0 - cy) ** 2 + (xs + x0 - cx) ** 2)
        return (ox + (xs[i] + x0 + 0.5) * res, oy + (ys[i] + y0 + 0.5) * res)

    def on_event(self, m):
        try:
            e = json.loads(m.data)
        except Exception:
            return
        k = e.get('event')
        if k == 'stuck':
            if self.mode == EXPLORE and self.goal_xy:
                self.bad.append(self.goal_xy)
            if self.gh is not None:
                try:
                    self.gh.cancel_goal_async()
                except Exception:
                    pass
            self.gh, self.busy = None, False
        elif k == 'replan':
            if self.mode == GOTO and self.target:
                self.say('Re-planning to (%.1f, %.1f).' % self.target)
                self.send_goal(*self.target)
            elif self.mode == FOLLOW:
                self.last_follow_goal = None
        elif k == 'fallen':
            pa = getattr(self, 'prev_active', None)
            if self.mode in (GOTO, PATROL, EXPLORE, FOLLOW):
                self.resume = (self.mode, self.target)
            elif pa and time.time() - pa[2] < 3 and pa[0] in (GOTO, PATROL, EXPLORE, FOLLOW):
                self.resume = pa[:2]
        elif k == 'recovered' and self.resume:
            mode, tgt = self.resume
            self.resume = None
            if mode == GOTO and tgt:
                self.say('Back on my feet: continuing to (%.1f, %.1f).' % tgt)
                self.goto_xy(*tgt)
            elif mode == EXPLORE:
                self.start_explore()
            elif mode == PATROL:
                self.on_cmd(String(data='patrol'))
            elif mode == FOLLOW:
                self.on_cmd(String(data='follow me'))

    # ---------- frontier exploration
    def frontiers(self):
        m = self.map
        if m is None:
            return []
        a = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        free = (a == 0).astype(np.uint8)
        unk = (a == -1).astype(np.uint8)
        occ = (a > 50).astype(np.uint8)
        res = m.info.resolution
        dt = cv2.distanceTransform((occ == 0).astype(np.uint8), cv2.DIST_L2, 5) * res
        f = ((free == 1) & (cv2.dilate(unk, np.ones((3, 3), np.uint8)) == 1)).astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(f, connectivity=8)
        sy, sx = np.nonzero((free == 1) & (dt >= 0.5))       # cells the robot can safely stand on
        if len(sx) == 0:
            return []
        step = max(1, len(sx) // 6000)
        sx, sy = sx[::step], sy[::step]
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        out = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.min_frontier:
                continue
            cx, cy = cent[i]
            k = np.argmin((sx - cx) ** 2 + (sy - cy) ** 2)
            if math.hypot(sx[k] - cx, sy[k] - cy) * res > 3.0:
                continue
            out.append((ox + (sx[k] + 0.5) * res, oy + (sy[k] + 0.5) * res, int(stats[i, cv2.CC_STAT_AREA])))
        return out

    def explore_step(self):
        p = self.pose()
        if p is None or self.map is None:
            return
        fr = [f for f in self.frontiers() if self.in_bounds(f) and all(math.hypot(f[0] - b[0], f[1] - b[1]) > 0.7 for b in self.bad)]
        if not fr:
            self.no_frontier += 1
            if self.no_frontier >= 4:
                self.finish_explore()
            return
        self.no_frontier = 0
        f = min(fr, key=lambda f: math.hypot(f[0] - p[0], f[1] - p[1]) - 0.02 * f[2])
        self.explored_goals += 1
        self.send_goal(f[0], f[1])

    def in_bounds(self, f):
        b = self.bounds1 if self.floor == 1 else self.bounds
        return b is None or (b[0] < f[0] < b[2] and b[1] < f[1] < b[3])

    def finish_explore(self):
        self.mode = IDLE
        path = os.path.join(self.map_dir, 'm20_room')
        if self.map_topic == '/lidar_map':
            self.pub_cmd_map.publish(String(data='save'))
            path = os.path.join(self.map_dir, 'room_latest')
        else:
          try:
            subprocess.run(['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', path, '--ros-args', '-p', 'save_map_timeout:=8000.0'],
                           timeout=30, capture_output=True)
          except Exception:
            pass
        self.say('Exploration finished after %d goals in %.0f s. Map saved to %s.yaml. Returning home.' % (self.explored_goals, time.time() - self.explore_t0, path))
        self.go_home()

    # ---------- follow
    def follow_step(self):
        p = self.pose()
        if p is None or self.person is None:
            return
        t, brg, rng = self.person
        if time.time() - t > 3.0:
            return
        if rng <= self.follow_dist + 0.3:
            return
        px = p[0] + rng * math.cos(p[2] + brg)
        py = p[1] + rng * math.sin(p[2] + brg)
        gx = p[0] + (rng - self.follow_dist) * math.cos(p[2] + brg)
        gy = p[1] + (rng - self.follow_dist) * math.sin(p[2] + brg)
        if self.last_follow_goal and math.hypot(gx - self.last_follow_goal[0], gy - self.last_follow_goal[1]) < 0.5 and self.busy:
            return
        self.last_follow_goal = (gx, gy)
        self.send_goal(gx, gy, math.atan2(py - gy, px - gx))

    def no_progress(self, p):
        """explore goal not getting closer for 15 s (blocked doorway, person standing in the way, goal behind a wall)"""
        if p is None or not self.goal_xy:
            return False
        d = math.hypot(self.goal_xy[0] - p[0], self.goal_xy[1] - p[1])
        best = getattr(self, 'best_d', None)
        if best is None or self.goal_xy != getattr(self, 'best_goal', None) or d < best[0] - 0.3:
            self.best_d, self.best_goal = (d, time.time()), self.goal_xy
            return False
        if time.time() - best[1] > 15:
            self.say('No progress towards (%.1f, %.1f) for 15 s: skipping it.' % self.goal_xy)
            return True
        return False

    # ---------- loops
    def tick(self):
        p = self.pose()
        if p and self.home is None:
            self.home = (p[0], p[1])
        if self.mode == EXPLORE and not self.busy:
            self.explore_step()
        elif self.mode == EXPLORE and self.busy and (time.time() - self.goal_t > 40 or self.no_progress(p)):
            if self.goal_xy:
                self.bad.append(self.goal_xy)
            self.stop(quiet=True)
            self.mode = EXPLORE
        elif self.mode == FOLLOW:
            self.follow_step()
        elif self.mode == PATROL and not self.busy and self.queue:
            x, y, n = self.queue[0]
            self.send_goal(x, y)
        elif self.mode == GOTO and self.busy and time.time() - self.goal_t > 180:
            self.stop()

    def state_tick(self):
        p = self.pose()
        self.pub_state.publish(String(data=json.dumps(dict(mode=self.mode, busy=self.busy, goal=self.goal_xy,
                                                           pose=None if not p else [round(p[0], 2), round(p[1], 2), round(p[2], 2)]))))


def main():
    rclpy.init()
    n = Brain()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == '__main__':
    main()

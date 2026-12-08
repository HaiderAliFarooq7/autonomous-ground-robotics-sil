#!/usr/bin/env python3
"""save the current lidar map with the robot, its planned path and the named places as a PNG (debug view)"""
import rclpy, time, sys, json, numpy as np, cv2, math
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid, Odometry, Path
sys.path.insert(0, '/home/haider/m20_sim')
import terrain as T
rclpy.init(); n = Node('mapshot'); M = {}
q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
TOPICS = (sys.argv[2],) if len(sys.argv) > 2 else ('/lidar_map', '/map')
for topic in TOPICS:
    n.create_subscription(OccupancyGrid, topic, lambda m: M.__setitem__('map', m), q)
    n.create_subscription(OccupancyGrid, topic, lambda m: M.__setitem__('map', m), 1)
n.create_subscription(Odometry, '/odom', lambda m: M.__setitem__('odom', m), 10)
n.create_subscription(Path, '/plan', lambda m: M.__setitem__('plan', m), 1)
t0 = time.time()
while time.time() - t0 < 6 and not ('map' in M and 'odom' in M): rclpy.spin_once(n, timeout_sec=0.1)
t0 = time.time()
while time.time() - t0 < 2: rclpy.spin_once(n, timeout_sec=0.1)
m = M['map']; a = np.array(m.data, np.int16).reshape(m.info.height, m.info.width)
img = np.full(a.shape + (3,), 200, np.uint8); img[a == 0] = 255; img[a > 50] = 0
res, ox, oy = m.info.resolution, m.info.origin.position.x, m.info.origin.position.y
S = 4; img = cv2.flip(cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST), 0).copy(); HH = img.shape[0]
px = lambda x, y: (int((x - ox) / res * S), HH - 1 - int((y - oy) / res * S))
for name, (x, y) in T.PLACES.items():
    cv2.circle(img, px(x, y), 6, (0, 140, 255), -1); cv2.putText(img, name, px(x + 0.1, y + 0.1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 90, 200), 1)
if 'plan' in M:
    pts = [px(p.pose.position.x, p.pose.position.y) for p in M['plan'].poses]
    for i in range(1, len(pts)): cv2.line(img, pts[i - 1], pts[i], (255, 0, 0), 2)
o = M['odom'].pose.pose; yaw = math.atan2(2 * (o.orientation.w * o.orientation.z), 1 - 2 * o.orientation.z ** 2)
c = px(o.position.x, o.position.y); cv2.circle(img, c, 10, (0, 0, 255), 2)
cv2.line(img, c, px(o.position.x + 0.5 * math.cos(yaw), o.position.y + 0.5 * math.sin(yaw)), (0, 0, 255), 2)
# crop to known area
ys, xs = np.nonzero(cv2.flip(cv2.resize((a >= 0).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST), 0))
if len(xs): img = img[max(0, ys.min() - 20):ys.max() + 20, max(0, xs.min() - 20):xs.max() + 20]
out = sys.argv[1] if len(sys.argv) > 1 else '/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP/remote/mapshot.png'
cv2.imwrite(out, img); print('saved', out, img.shape, 'robot', round(o.position.x, 2), round(o.position.y, 2))

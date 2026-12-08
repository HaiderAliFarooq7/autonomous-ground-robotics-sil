import math, json, time
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
rclpy.init(); n = Node('scan_dump'); S = {}
for t in ('/scan', '/lidar_front/scan', '/lidar_rear/scan'):
    n.create_subscription(LaserScan, t, lambda m, t=t: S.setdefault(t, m), qos_profile_sensor_data)
G = []
n.create_subscription(OccupancyGrid, '/lidar_map', lambda m: G.append(m), 1)
t0 = time.time()
while (len(S) < 3 or not G) and time.time() - t0 < 15: rclpy.spin_once(n, timeout_sec=0.3)
for k, m in S.items():
    r = np.array(m.ranges, np.float32)
    print(k, 'n', len(r), 'fov', round(math.degrees(m.angle_min)), round(math.degrees(m.angle_max)), 'range_max', m.range_max,
          'finite', int(np.isfinite(r).sum()), 'inf', int(np.isinf(r).sum()), 'nan', int(np.isnan(r).sum()),
          'min', float(np.nanmin(np.where(np.isfinite(r), r, np.nan))) if np.isfinite(r).any() else None,
          'max_finite', float(r[np.isfinite(r)].max()) if np.isfinite(r).any() else None)
    idx = [0, len(r) // 4, len(r) // 2, 3 * len(r) // 4, len(r) - 1]
    print('   samples', [round(float(r[i]), 2) for i in idx])
if G:
    g = np.array(G[-1].data, np.int8)
    print('map free', int((g == 0).sum()), 'occ', int((g > 50).sum()), 'unknown', int((g < 0).sum()), 'origin', G[-1].info.origin.position.x, G[-1].info.origin.position.y)

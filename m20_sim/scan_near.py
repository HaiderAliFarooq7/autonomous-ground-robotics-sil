import rclpy, math
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
rclpy.init(); n = Node('scan_near'); got = []
n.create_subscription(LaserScan, '/scan', lambda m: got.append(m), qos_profile_sensor_data)
import time; t = time.time()
while not got and time.time() - t < 10: rclpy.spin_once(n, timeout_sec=0.5)
m = got[0]
pts = [(round(math.degrees(m.angle_min + i * m.angle_increment)), round(r, 2)) for i, r in enumerate(m.ranges) if math.isfinite(r) and r < 1.0]
print('near-field returns (deg, m):', pts[:40], 'count', len(pts))
print('min range', min((r for r in m.ranges if math.isfinite(r)), default=None))

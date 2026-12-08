import time, math, numpy as np, rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
rclpy.init(); n = Node('track_test'); S = []
n.create_subscription(Odometry, '/odom', lambda m: S.append((m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z)), 10)
pub = n.create_publisher(Twist, '/cmd_vel_safe', 10)
def run(vx, wz, dur):
    S.clear(); t0 = time.time()
    while time.time() - t0 < dur:
        m = Twist(); m.linear.x = float(vx); m.angular.z = float(wz); pub.publish(m); rclpy.spin_once(n, timeout_sec=0.03)
    a = np.array(S[len(S)//3:]); return a.mean(0), a.std(0)
run(0, 0, 3)
for vx, wz in [(0,0.15),(0,0.3),(0,0.5),(0,-0.3),(0,0.8),(0.3,0),(0.3,0.15),(0.3,-0.15)]:
    m, s = run(vx, wz, 6); print('cmd vx=%.2f wz=%.2f -> vx=%.2f vy=%.2f wz=%.2f (sd wz %.2f)' % (vx, wz, m[0], m[1], m[2], s[2]), flush=True)

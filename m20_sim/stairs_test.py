import time, math, rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String
rclpy.init(); n = Node('stairs_test'); D = {}
n.create_subscription(Odometry, '/odom', lambda m: D.__setitem__('od', m), 10)
n.create_subscription(String, '/m20/posture_state', lambda m: D.__setitem__('ps', m.data), 10)
n.create_subscription(String, '/m20/reply', lambda m: print('  REPLY', m.data, flush=True), 10)
pc = n.create_publisher(String, '/m20/command', 10)
def spin(t):
    t0 = time.time()
    while time.time() - t0 < t: rclpy.spin_once(n, timeout_sec=0.05)
spin(2); pc.publish(String(data='go upstairs')); spin(0.3); pc.publish(String(data='go upstairs'))
t0 = time.time(); k = 0
while time.time() - t0 < 150:
    spin(1.0); o = D['od'].pose.pose; q = o.orientation
    pitch = math.degrees(math.asin(max(-1, min(1, 2*(q.w*q.y-q.z*q.x))))); roll = math.degrees(math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y)))
    if k % 3 == 0: print('t=%3.0f x=%.2f y=%.2f z=%.2f pitch=%.0f roll=%.0f | %s' % (time.time()-t0, o.position.x, o.position.y, o.position.z, pitch, roll, D.get('ps')), flush=True)
    k += 1
    if o.position.z > 1.45: print('ON FIRST FLOOR', flush=True); break

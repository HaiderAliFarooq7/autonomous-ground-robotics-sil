import sys, time, math, rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
rclpy.init(); n = Node('policy_test'); D = {}
n.create_subscription(Odometry, '/odom', lambda m: D.__setitem__('od', m), 10)
n.create_subscription(String, '/m20/posture_state', lambda m: D.__setitem__('ps', m.data), 10)
pub = n.create_publisher(Twist, '/cmd_vel_safe', 10)
def spin(t):
    t0 = time.time()
    while time.time() - t0 < t: rclpy.spin_once(n, timeout_sec=0.02)
def show(tag):
    o = D['od'].pose.pose; q = o.orientation
    yaw = math.degrees(math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))
    v = D['od'].twist.twist
    print('vel=%.2f,%.2f wz=%.2f' % (v.linear.x, v.linear.y, v.angular.z), end=' ')
    print('%-8s x=%.2f y=%.2f z=%.2f yaw=%.0f | %s' % (tag, o.position.x, o.position.y, o.position.z, yaw, D.get('ps')), flush=True)
spin(2)
for plan in [(0, 0, 0, 3, 'idle'), (0, 0, 0.2, 5, 'wz .2'), (0, 0, 0.35, 5, 'wz .35'), (0, 0, 0.7, 5, 'wz .7'), (0, 0, -0.35, 5, 'wz -.35'), (0.4, 0, 0.3, 6, 'v.4 w.3'), (0, 0, 0, 3, 'stop')]:
    vx, vy, wz, dur, tag = plan; t0 = time.time()
    while time.time() - t0 < dur:
        m = Twist(); m.linear.x = float(vx); m.linear.y = float(vy); m.angular.z = float(wz); pub.publish(m); spin(0.05)
        if int((time.time() - t0) * 2) % 4 == 0 and abs((time.time() - t0) * 2 - round((time.time() - t0) * 2)) < 0.06: show(tag)
show('end')

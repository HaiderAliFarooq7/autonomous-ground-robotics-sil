import time, math, rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
rclpy.init(); n = Node('cmdlog'); D = {'c': Twist()}
n.create_subscription(Odometry, '/odom', lambda m: D.__setitem__('od', m), 10)
n.create_subscription(Twist, '/cmd_vel', lambda m: D.__setitem__('c', m), 10)
n.create_subscription(Twist, '/cmd_vel_safe', lambda m: D.__setitem__('s', m), 10)
n.create_subscription(String, '/m20/reply', lambda m: print('  REPLY', m.data, flush=True), 10)
pc = n.create_publisher(String, '/m20/command', 10)
def spin(t):
    t0 = time.time()
    while time.time() - t0 < t: rclpy.spin_once(n, timeout_sec=0.05)
spin(2); pc.publish(String(data='go upstairs')); spin(0.3); pc.publish(String(data='go upstairs'))
for i in range(60):
    spin(2.5); o = D['od'].pose.pose; q = o.orientation; yaw = math.degrees(math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))); c = D['c']; s = D.get('s', Twist())
    print('x=%.2f y=%.2f yaw=%.0f | nav cmd v=%.2f w=%.2f | safe v=%.2f w=%.2f | meas v=%.2f w=%.2f' % (o.position.x, o.position.y, yaw, c.linear.x, c.angular.z, s.linear.x, s.angular.z, D['od'].twist.twist.linear.x, D['od'].twist.twist.angular.z), flush=True)

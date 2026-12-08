import sys, time, math, numpy as np, cv2, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from geometry_msgs.msg import Twist
out = sys.argv[1]
rclpy.init(); n = Node('body_test'); D = {}
n.create_subscription(Image, '/surveillance_camera/image_raw', lambda m: D.__setitem__('img', m), qos_profile_sensor_data)
n.create_subscription(JointState, '/joint_states', lambda m: D.__setitem__('js', m), 10)
n.create_subscription(Odometry, '/odom', lambda m: D.__setitem__('od', m), 10)
pp = n.create_publisher(String, '/m20/posture', 10); tp = n.create_publisher(Twist, '/cmd_vel_teleop', 10)
def spin(t):
    t0 = time.time()
    while time.time() - t0 < t: rclpy.spin_once(n, timeout_sec=0.05)
def snap(tag):
    spin(1.0); m = D['img']; a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    cv2.imwrite('%s/body_%s.jpg' % (out, tag), a[:, :, ::-1])
    q = D['od'].pose.pose.orientation; z = D['od'].pose.pose.position.z
    pitch = math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x)))); roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    js = dict(zip(D['js'].name, D['js'].position))
    print(tag, 'z=%.3f pitch=%.3f roll=%.3f' % (z, pitch, roll), {k[:8]: round(v, 2) for k, v in js.items() if 'wheel' not in k and k.startswith(('fl', 'hl'))})
spin(3); snap('stand')
for p in ('head_down', 'crouch', 'lean_left', 'head_up', 'stand'):
    pp.publish(String(data=p)); spin(5); snap(p)
t = Twist(); t.linear.x = 0.4
w0 = dict(zip(D['js'].name, D['js'].position))['fl_wheel_joint']
for _ in range(30): tp.publish(t); spin(0.1)
w1 = dict(zip(D['js'].name, D['js'].position))['fl_wheel_joint']
print('wheel rotated rad', round(w1 - w0, 2), 'odom x', round(D['od'].pose.pose.position.x, 2))

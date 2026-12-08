import sys, time, math, numpy as np, cv2, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from std_msgs.msg import String
out = sys.argv[1]; targets = [tuple(map(float, a.split(','))) for a in sys.argv[2:]]
rclpy.init(); n = Node('gate_test'); D = {}
n.create_subscription(Image, '/surveillance_camera/image_raw', lambda m: D.__setitem__('img', m), qos_profile_sensor_data)
n.create_subscription(Odometry, '/odom', lambda m: D.__setitem__('od', m), 10)
n.create_subscription(String, '/m20/posture_state', lambda m: D.__setitem__('ps', m.data), 10)
n.create_subscription(String, '/m20/reply', lambda m: print('  REPLY', m.data), 10)
pc = n.create_publisher(String, '/m20/command', 10)
def spin(t):
    t0 = time.time()
    while time.time() - t0 < t: rclpy.spin_once(n, timeout_sec=0.05)
def pose():
    o = D['od'].pose.pose; q = o.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    pitch = math.asin(max(-1, min(1, 2*(q.w*q.y-q.z*q.x)))); roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
    return o.position.x, o.position.y, o.position.z, yaw, pitch, roll
spin(3)
k = 0
for tx, ty in targets:
    pc.publish(String(data='go to %.2f %.2f' % (tx, ty))); spin(0.3); pc.publish(String(data='go to %.2f %.2f' % (tx, ty)))
    t0 = time.time(); worst = [0, 0]
    while time.time() - t0 < 110:
        spin(0.5); x, y, z, yaw, p, r = pose(); worst = [max(worst[0], abs(p)), max(worst[1], abs(r))]
        near = abs(x + 3) < 1.6 and abs(y + 1.5) < 1.6
        if near and k % 2 == 0:
            m = D['img']; a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            cv2.imwrite('%s/gate_%03d.jpg' % (out, k), a[:, :, ::-1])
        if near:
            print('t=%.0f x=%.2f y=%.2f yaw=%.0f z=%.2f pitch=%.2f roll=%.2f %s' % (time.time()-t0, x, y, math.degrees(yaw), z, p, r, D.get('ps')))
        k += 1
        if math.hypot(x - tx, y - ty) < 0.5: break
    print('target', tx, ty, 'reached' if math.hypot(x-tx, y-ty) < 0.6 else 'NOT reached', 'at %.2f %.2f' % (x, y), 'worst pitch/roll %.2f %.2f' % tuple(worst))

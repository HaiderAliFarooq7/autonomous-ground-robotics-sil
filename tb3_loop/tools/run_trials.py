import argparse
import csv
import math
import os
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

GOALS = {'A': (-0.51, -0.72), 'B': (0.50, 0.74)}


class Trials(Node):
    def __init__(self):
        super().__init__('trial_runner')
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.create_subscription(String, '/tb3_loop/status', self.on_status, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.status = None
        self.min_range = float('inf')

    def on_status(self, msg):
        self.status = msg.data

    def on_scan(self, msg):
        r = [v for v in msg.ranges if msg.range_min < v < msg.range_max and math.isfinite(v)]
        if r:
            self.min_range = min(self.min_range, min(r))

    def send(self, xy):
        m = PoseStamped()
        m.header.frame_id = 'map'
        m.pose.position.x, m.pose.position.y = xy
        m.pose.orientation.w = 1.0
        self.goal_pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--label', default='run')
    ap.add_argument('--out', default=os.path.expanduser('~/tb3_loop/results'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    node = Trials()
    for _ in range(20):
        rclpy.spin_once(node, timeout_sec=0.1)
    rows = []
    order = ['A', 'B'] * a.n
    for k, name in enumerate(order[:a.n]):
        node.status = None
        node.min_range = float('inf')
        node.send(GOALS[name])
        t0 = time.time()
        while node.status is None and time.time() - t0 < 240:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.status is None:
            rows.append([k + 1, name, 'noreply', '', '', ''])
        else:
            st, err, secs = node.status.split(',')
            rows.append([k + 1, name, st, float(err), float(secs), round(node.min_range, 3)])
        print(rows[-1])
        time.sleep(2.0)
    path = os.path.join(a.out, 'sil_trials_%s.csv' % a.label)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['trial', 'goal', 'status', 'goal_error_m', 'time_s', 'min_scan_range_m'])
        w.writerows(rows)
    ok = [r for r in rows if r[2] == 'done']
    print('success %d/%d' % (len(ok), len(rows)))
    if ok:
        print('mean time %.1f s, mean goal error %.3f m, worst scan range %.3f m'
              % (sum(r[4] for r in ok) / len(ok), sum(r[3] for r in ok) / len(ok), min(r[5] for r in ok)))
    print('saved', path)
    node.destroy_node()
    rclpy.shutdown()


main()

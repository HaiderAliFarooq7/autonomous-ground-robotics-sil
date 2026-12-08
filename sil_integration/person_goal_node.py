#!/usr/bin/env python3
import math
import os
import sys

import json

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ros_img
import sil_logic as sl

try:
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
    HAVE_VM = True
except Exception:
    HAVE_VM = False

COLORS = {'STATIC': (0, 0, 255), 'WALKING': (0, 200, 0),
          'RUNNING': (0, 165, 255), 'UNKNOWN': (200, 200, 200)}


class PersonGoalNode(Node):
    def __init__(self):
        super().__init__('person_goal_node')
        d = self.declare_parameter
        d('image_topic', '/surveillance_camera/image_raw')
        d('map_yaml', os.path.expanduser('~/turtlebot3_world_map.yaml'))
        d('model', 'yolov8n.pt')
        d('conf', 0.25)
        d('imgsz', 640)
        d('rate_hz', 5.0)
        d('stay_secs', 5.0)
        d('static_thr', 0.15)
        d('run_thr', 1.8)
        d('gate', 1.0)
        d('grid_step', 0.25)
        d('standoff', 0.5)
        d('robot_margin', 0.25)
        d('map_dx', 0.0)
        d('map_dy', 0.0)
        d('show', False)
        d('calib_file', os.path.expanduser('~/sil_integration/calib.json'))
        self.declare_parameter('device', 'cpu', ParameterDescriptor(dynamic_typing=True))
        d('save_dir', '')
        g = self.get_parameter
        self.image_topic = g('image_topic').value
        self.conf = float(g('conf').value)
        self.imgsz = int(g('imgsz').value)
        self.grid_step = float(g('grid_step').value)
        self.standoff = float(g('standoff').value)
        self.margin = float(g('robot_margin').value)
        self.dx = float(g('map_dx').value)
        self.dy = float(g('map_dy').value)
        self.show = bool(g('show').value)
        self.calib = None
        cf = g('calib_file').value
        if cf and os.path.exists(cf):
            self.calib = json.load(open(cf))
            self.get_logger().info('using measured person-position correction from %s' % cf)
        else:
            self.get_logger().warn('no calibration file, using map_dx/map_dy offsets (%.2f, %.2f)' % (self.dx, self.dy))
        dev = str(g('device').value)
        self.device = int(dev) if dev.isdigit() else dev
        self.save_dir = g('save_dir').value
        self.last_save = 0.0
        self.goal_count = 0

        self.hinv = sl.pixel_to_world_matrix()
        self.tracker = sl.PersonTracker(
            gate=float(g('gate').value), static_thr=float(g('static_thr').value),
            run_thr=float(g('run_thr').value), stay_secs=float(g('stay_secs').value))

        self.omap = None
        try:
            self.omap = sl.OccupancyMap.from_yaml(g('map_yaml').value)
            self.get_logger().info('map loaded: %s' % g('map_yaml').value)
        except Exception as e:
            self.get_logger().warn('map not loaded (%s): goals will not be feasibility-checked' % e)

        from ultralytics import YOLO
        self.model = YOLO(g('model').value)

        self.latest = None
        self.last_t = None
        self.robot_xy = None
        self.create_subscription(Image, self.image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_pose, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.have_amcl = False
        self.pub_vm = self.create_publisher(Detection2DArray, '/vision/detections', 10) if HAVE_VM else None
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.act_pub = self.create_publisher(String, '/person_activity', 10)
        self.det_pub = self.create_publisher(String, '/fyp/detections', 10)
        self.ann_pub = self.create_publisher(CompressedImage, '/vision/annotated/compressed', 5)
        self.create_timer(1.0 / float(g('rate_hz').value), self.tick)
        self.get_logger().info('listening on %s' % self.image_topic)

    def on_image(self, msg):
        self.latest = msg

    def on_odom(self, msg):
        if not self.have_amcl:
            p = msg.pose.pose.position
            self.robot_xy = (p.x, p.y)

    def on_pose(self, msg):
        p = msg.pose.pose.position
        self.have_amcl = True
        self.robot_xy = (p.x, p.y)

    @staticmethod
    def to_bgr(msg):
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        if msg.encoding in ('rgb8', 'bgr8'):
            arr = raw.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr.copy()
        if msg.encoding == 'mono8':
            arr = raw.reshape(msg.height, msg.step)[:, :msg.width]
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        raise ValueError('unsupported encoding ' + msg.encoding)

    def tick(self):
        msg = self.latest
        if msg is None:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_t is not None and t <= self.last_t:
            return
        self.last_t = t
        frame = self.to_bgr(msg)
        res = self.model.predict(frame, classes=[0], conf=self.conf, imgsz=self.imgsz,
                                 verbose=False, device=self.device)[0]
        pts, boxes = [], []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            if self.calib:
                mx, my = sl.pixel_to_map(self.hinv, (x1 + x2) / 2.0, y2)
                mx, my = sl.apply_correction(self.calib, mx, my)
            else:
                mx, my = sl.pixel_to_map(self.hinv, (x1 + x2) / 2.0, y2, self.dx, self.dy)
            pts.append((mx, my))
            boxes.append((x1, y1, x2, y2))
        tracks = self.tracker.update(t, pts)

        for k in tracks:
            self.act_pub.publish(String(data='%d,%s,%.2f,%.2f,%.2f' % (k.id, k.state, k.x, k.y, k.speed)))

        for k, ax, ay in self.tracker.pop_stay_events(t):
            self.send_goal(k.id, ax, ay)
            self.goal_count += 1
            if self.save_dir:
                cv2.imwrite(os.path.join(self.save_dir, 'vision_goal_%d.jpg' % self.goal_count), frame)

        dets = []
        for (x1, y1, x2, y2), (mx, my) in zip(boxes, pts):
            k = min(tracks, key=lambda q: math.hypot(q.x - mx, q.y - my), default=None)
            st = k.state if k else 'UNKNOWN'
            col = COLORS.get(st, (255, 255, 255))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            label = '%s %s (%.1f,%.1f)' % ('ID%d' % k.id if k else '', st, mx, my)
            if k and st == 'STATIC':
                label += ' %.0fs' % k.static_secs(t)
            cv2.putText(frame, label, (int(x1), max(15, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            dets.append(dict(id=k.id if k else -1, state=st, x=round(mx, 2), y=round(my, 2),
                             bbox=[round(x1), round(y1), round(x2), round(y2)]))
        self.det_pub.publish(String(data=json.dumps(dets)))
        if self.pub_vm is not None:
            self.publish_vm(msg.header, dets)
        self.ann_pub.publish(ros_img.bgr_to_compressed(frame, msg.header.stamp, 75))
        if self.show:
            cv2.imshow('person_goal_node', frame)
            cv2.waitKey(1)
        self.frame_out = frame
        if self.save_dir and t - self.last_save > 2.0:
            self.last_save = t
            cv2.imwrite(os.path.join(self.save_dir, 'vision_latest.jpg'), frame)

    def publish_vm(self, header, dets):
        arr = Detection2DArray()
        arr.header = header
        for d in dets:
            x1, y1, x2, y2 = d['bbox']
            det = Detection2D()
            det.header = header
            det.id = str(d['id'])
            det.bbox.center.position.x, det.bbox.center.position.y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            det.bbox.size_x, det.bbox.size_y = float(x2 - x1), float(y2 - y1)
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id = 'person_' + d['state'].lower()
            h.hypothesis.score = 1.0
            det.results.append(h)
            arr.detections.append(det)
        self.pub_vm.publish(arr)

    def send_goal(self, tid, px, py):
        gx, gy = sl.standoff_goal((px, py), self.robot_xy, self.standoff)
        gx, gy = sl.snap(gx, gy, self.grid_step)
        if self.omap is not None:
            free = self.omap.nearest_free(gx, gy, self.margin, self.grid_step)
            if free is None:
                self.get_logger().warn('track %d stayed at (%.2f,%.2f) but no free goal nearby' % (tid, px, py))
                return
            gx, gy = free
        yaw = 0.0
        if self.robot_xy is not None:
            yaw = math.atan2(py - gy, px - gx)
        qx, qy, qz, qw = sl.yaw_to_quat(yaw)
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = gx
        goal.pose.position.y = gy
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw
        self.goal_pub.publish(goal)
        self.get_logger().info('GOAL sent: (%.2f, %.2f) for person at (%.2f, %.2f), track %d'
                               % (gx, gy, px, py, tid))


def main():
    rclpy.init()
    node = PersonGoalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point
from cv_bridge import CvBridge
from ultralytics import YOLO
import cv2
import math
import time
from collections import defaultdict, deque

class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt')
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10)
        self.aim_publisher = self.create_publisher(Point, '/turret/aim_target', 10)

        self.img_width = 640
        self.img_height = 480
        self.h_fov = 1.396
        self.v_fov = self.h_fov * (self.img_height / self.img_width)

        self.DEPTH_CONST = 1200.0
        self.track_history = defaultdict(lambda: deque(maxlen=8))

        self.STATIC_THRESHOLD = 0.05
        self.RUNNING_THRESHOLD = 0.6

        cv2.namedWindow('YOLO Detection + Motion', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('YOLO Detection + Motion', 960, 720)

        self.get_logger().info('YOLO Detector + 3D Motion Analysis started...')

    def classify_motion(self, speed):
        if speed < self.STATIC_THRESHOLD:
            return "STATIC"
        elif speed < self.RUNNING_THRESHOLD:
            return "WALKING"
        else:
            return "RUNNING"

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        results = self.model.track(frame, persist=True, verbose=False)
        annotated_frame = results[0].plot()
        now = time.time()

        if results[0].boxes.id is not None:
            for box, track_id, cls in zip(results[0].boxes.xyxy, results[0].boxes.id, results[0].boxes.cls):
                x1, y1, x2, y2 = box
                cx = float((x1 + x2) / 2)
                cy = float((y1 + y2) / 2)
                box_height = float(y2 - y1)
                tid = int(track_id)
                label = self.model.names[int(cls)]

                pan_angle = ((cx - self.img_width / 2) / (self.img_width / 2)) * (self.h_fov / 2)
                tilt_angle = ((cy - self.img_height / 2) / (self.img_height / 2)) * (self.v_fov / 2)

                depth_m = self.DEPTH_CONST / box_height if box_height > 0 else 10.0
                lateral_m = depth_m * math.tan(pan_angle)

                history = self.track_history[tid]
                history.append((now, lateral_m, depth_m))

                motion_state = "STATIC"
                direction_deg = 0.0
                speed = 0.0

                if len(history) >= 2:
                    t_old, lat_old, d_old = history[0]
                    t_new, lat_new, d_new = history[-1]
                    dt = t_new - t_old
                    if dt > 0:
                        d_lateral = lat_new - lat_old
                        d_depth = d_new - d_old
                        speed = math.hypot(d_lateral, d_depth) / dt
                        motion_state = self.classify_motion(speed)
                        if speed > self.STATIC_THRESHOLD:
                            angle = math.degrees(math.atan2(d_lateral, d_depth))
                            if angle < 0:
                                angle += 360
                            direction_deg = angle

                text = f'{motion_state} {speed:.2f}m/s dir={direction_deg:.0f}deg'
                cv2.putText(annotated_frame, text, (int(x1), int(y2) + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                self.get_logger().info(
                    f'ID {tid} ({label}): {motion_state}, speed={speed:.2f}m/s, dir={direction_deg:.1f}deg, depth={depth_m:.1f}m'
                )

                if tid == int(results[0].boxes.id[0]):
                    aim_msg = Point()
                    aim_msg.x = pan_angle
                    aim_msg.y = tilt_angle
                    aim_msg.z = 0.0
                    self.aim_publisher.publish(aim_msg)

        cv2.imshow('YOLO Detection + Motion', annotated_frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

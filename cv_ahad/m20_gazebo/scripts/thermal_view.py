#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO
import cv2

class ThermalDetector(Node):
    def __init__(self):
        super().__init__('thermal_detector')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt')
        self.subscription = self.create_subscription(
            Image,
            '/camera_thermal/image_raw',
            self.image_callback,
            10)
        self.get_logger().info('Thermal detector started...')

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal_colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

        results = self.model.track(thermal_colored, persist=True, verbose=False)
        annotated_frame = results[0].plot()

        cv2.imshow('Thermal Detection', annotated_frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = ThermalDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

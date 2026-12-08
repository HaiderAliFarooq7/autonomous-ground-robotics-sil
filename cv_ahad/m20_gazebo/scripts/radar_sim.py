#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point
from cv_bridge import CvBridge
from ultralytics import YOLO
import random

class RadarSim(Node):
    def __init__(self):
        super().__init__('radar_sim')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt')
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10)
        self.radar_publisher = self.create_publisher(Point, '/radar/target_range', 10)
        self.get_logger().info('Radar simulation node started...')

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        results = self.model.track(frame, persist=True, verbose=False)

        if results[0].boxes.id is not None:
            box = results[0].boxes.xyxy[0]
            x1, y1, x2, y2 = box
            box_height = float(y2 - y1)

            # Bigger box in image = closer target. Fake a distance estimate from box size.
            if box_height > 0:
                fake_distance = max(0.5, 1200.0 / box_height)
            else:
                fake_distance = 10.0

            # Add small random noise, like a real radar would have
            fake_distance += random.uniform(-0.1, 0.1)

            radar_msg = Point()
            radar_msg.x = fake_distance
            radar_msg.y = 0.0
            radar_msg.z = 0.0
            self.radar_publisher.publish(radar_msg)

            self.get_logger().info(f'Radar: target at range = {fake_distance:.2f} m')

def main(args=None):
    rclpy.init(args=args)
    node = RadarSim()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

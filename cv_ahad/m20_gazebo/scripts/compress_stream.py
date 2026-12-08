#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge
import cv2


class CompressStream(Node):
    def __init__(self):
        super().__init__('compress_stream')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(CompressedImage, '/camera/image_raw/compressed', 10)
        self.sub = self.create_subscription(Image, '/camera/image_raw', self.callback, 10)
        self.frame_count = 0
        self.last_size_bytes = 0
        self.get_logger().info('Compressed streaming node started...')

    def callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        result, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not result:
            return
        out_msg = CompressedImage()
        out_msg.header = msg.header
        out_msg.format = 'jpeg'
        out_msg.data = encoded.tobytes()
        self.pub.publish(out_msg)
        self.frame_count += 1
        self.last_size_bytes = len(encoded)
        if self.frame_count % 30 == 0:
            raw_size = frame.shape[0] * frame.shape[1] * 3
            self.get_logger().info(
                'Compressed frame size: ' + str(self.last_size_bytes) + ' bytes'
                + ' (raw was ' + str(raw_size) + ' bytes, '
                + str(round(100 * self.last_size_bytes / raw_size, 1)) + '% of original)'
            )


def main(args=None):
    rclpy.init(args=args)
    node = CompressStream()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

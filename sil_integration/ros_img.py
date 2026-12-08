import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage, Image


def to_bgr(msg):
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        arr = raw.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr.copy()
    if msg.encoding == 'mono8':
        arr = raw.reshape(msg.height, msg.step)[:, :msg.width]
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    raise ValueError('unsupported encoding ' + msg.encoding)


def bgr_to_msg(bgr, stamp, frame_id):
    m = Image()
    m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.height, m.width = bgr.shape[:2]
    m.encoding = 'rgb8'
    m.step = m.width * 3
    m.data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
    return m


def bgr_to_compressed(bgr, stamp, quality=92):
    m = CompressedImage()
    m.header.stamp = stamp
    m.format = 'jpeg'
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    m.data = buf.tobytes() if ok else b''
    return m

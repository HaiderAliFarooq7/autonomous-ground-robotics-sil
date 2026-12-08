"""Virtual single 360 camera: stitch four co-located pinhole cameras (front, left, back, right)
into one equirectangular image. Pure numpy/cv2, no ROS, so it can be unit-tested."""
import math

import cv2
import numpy as np

# (name, yaw of the camera on the robot, rad, +yaw = to the left)
CAMS = [('camera', 0.0), ('camera_left', math.pi / 2), ('camera_back', math.pi), ('camera_right', -math.pi / 2)]


class Stitcher:
    def __init__(self, W=1280, H=320, lat_span_deg=50.0, cam_w=640, cam_h=480, hfov=1.62):
        self.W, self.H, self.cw, self.ch = W, H, cam_w, cam_h
        self.lat_span = math.radians(lat_span_deg)
        f = (cam_w / 2.0) / math.tan(hfov / 2.0)
        lon = (0.5 - (np.arange(W) + 0.5) / W) * 2 * math.pi      # image x grows to the right -> lon decreases
        lat = (0.5 - (np.arange(H) + 0.5) / H) * self.lat_span
        LON, LAT = np.meshgrid(lon, lat)
        dx, dy, dz = np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)
        best = np.full((H, W), -2.0)
        mx = np.zeros((H, W), np.float32)
        my = np.zeros((H, W), np.float32)
        for k, (_, yaw) in enumerate(CAMS):
            fx = math.cos(yaw) * dx + math.sin(yaw) * dy
            fy = -math.sin(yaw) * dx + math.cos(yaw) * dy
            with np.errstate(divide='ignore', invalid='ignore'):
                u = cam_w / 2.0 - f * fy / fx
                v = cam_h / 2.0 - f * dz / fx
            ok = (fx > 0.05) & (u >= 0) & (u <= cam_w - 1) & (v >= 0) & (v <= cam_h - 1) & (fx > best)
            best[ok] = fx[ok]
            mx[ok] = u[ok]
            my[ok] = v[ok] + k * cam_h
        self.covered = best > -2.0
        self.mx, self.my = mx, my
        self.px_per_rad_v = H / self.lat_span

    def stitch(self, front, left, back, right):
        """Each input is HxWx3 uint8 (cam_h x cam_w). Returns H x W x 3."""
        stack = np.vstack([front, left, back, right])
        return cv2.remap(stack, self.mx, self.my, cv2.INTER_LINEAR)

    def bearing(self, x_px):
        """Bearing in degrees for an equirect x pixel, 0 = robot front, + = left."""
        return math.degrees((0.5 - x_px / self.W) * 2 * math.pi)

    def range_from_bbox(self, y1, y2, person_h=1.7):
        h_rad = max(1e-3, (y2 - y1) / self.px_per_rad_v)
        return person_h / math.tan(min(h_rad, 1.4))

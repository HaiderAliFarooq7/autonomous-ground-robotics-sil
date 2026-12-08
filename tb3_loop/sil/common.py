import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from tb3mil.environment.grid_map import GridMap


def load_inflated_map(map_yaml, cell, radius, margin):
    gm = GridMap.from_nav2_map(os.path.expanduser(map_yaml), cell_size=cell)
    gm.inflate_obstacles(radius + margin)
    return gm


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def robot_pose(tf_buffer, frame='base_footprint'):
    import rclpy.time
    try:
        t = tf_buffer.lookup_transform('map', frame, rclpy.time.Time())
    except Exception:
        return None
    return (t.transform.translation.x, t.transform.translation.y,
            quat_to_yaw(t.transform.rotation))


def make_path(points, stamp, yaws=None):
    from nav_msgs.msg import Path
    from geometry_msgs.msg import PoseStamped
    msg = Path()
    msg.header.frame_id = 'map'
    msg.header.stamp = stamp
    for k, p in enumerate(points):
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = stamp
        ps.pose.position.x = float(p[0])
        ps.pose.position.y = float(p[1])
        yaw = 0.0 if yaws is None else float(yaws[k])
        ps.pose.orientation.z = math.sin(yaw / 2.0)
        ps.pose.orientation.w = math.cos(yaw / 2.0)
        msg.poses.append(ps)
    return msg


def path_points(msg):
    return [(p.pose.position.x, p.pose.position.y) for p in msg.poses]


def traj_is_free(gm, traj):
    for x, y, *_ in traj:
        if not gm.is_free(*gm.world_to_cell(x, y)):
            return False
    return True


def smooth_with_fallback(gm, gen, raw_pts, pruned_pts):
    candidates = [('pruned', pruned_pts)]
    for step in (8, 4, 2, 1):
        sub = list(raw_pts[::step])
        if sub[-1] != raw_pts[-1]:
            sub.append(raw_pts[-1])
        candidates.append(('raw/%d' % step, sub))
    traj, label = None, None
    for label, pts in candidates:
        traj = gen.generate(pts)
        if traj_is_free(gm, traj):
            return traj, label, True
    return traj, label, False

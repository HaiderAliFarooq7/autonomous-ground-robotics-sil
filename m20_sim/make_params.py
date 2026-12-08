#!/usr/bin/env python3
"""Writes SLAM and Nav2 parameter files for the M20 into the output dir (patches the stock ROS files)."""
import os
import sys
import yaml

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/m20_sim_out')
os.makedirs(OUT, exist_ok=True)
R = '/opt/ros/humble/share'


def walk(d, fn):
    if isinstance(d, dict):
        for k, v in list(d.items()):
            r = fn(k, v, d)
            walk(d[k], fn)
    elif isinstance(d, list):
        for v in d:
            walk(v, fn)


# ---- SLAM
s = yaml.safe_load(open(R + '/slam_toolbox/config/mapper_params_online_async.yaml'))
p = s['slam_toolbox']['ros__parameters']
p.update(odom_frame='odom', map_frame='map', base_frame='base_link', scan_topic='/scan', mode='mapping',
         resolution=0.05, max_laser_range=14.0, minimum_travel_distance=0.15, minimum_travel_heading=0.15,
         use_sim_time=True, transform_publish_period=0.05, map_update_interval=2.0)
yaml.safe_dump(s, open(OUT + '/slam_m20.yaml', 'w'))

# ---- Nav2
n = yaml.safe_load(open(R + '/nav2_bringup/params/nav2_params.yaml'))
LITE3 = os.environ.get('ROBOT', 'lite3') == 'lite3'
RADIUS = 0.27 if LITE3 else 0.42      # Lite3 body 0.61 x 0.37 m (DeepRobotics spec)
# speed limits from the open-loop calibration of each SDK policy in the simulator (Lite3: 0.50 m/s forward, 0.47 rad/s turn at the
# SDK command limits; tracking around the policy reaches ~0.45 / 0.5)
MAPT = os.environ.get('MAP_TOPIC', '/lidar_map')     # occupancy map from lidar_mapper_node (or /map from SLAM)
VMAX, WMAX, VDES = (0.45, 0.5, 0.4) if LITE3 else (0.65, 0.7, 0.6)


def patch(k, v, d):
    if k == 'robot_radius':
        d[k] = RADIUS
    elif k == 'inflation_radius':
        d[k] = 0.45 if LITE3 else 0.55
    elif k == 'cost_scaling_factor':
        d[k] = 3.0
    elif k == 'use_sim_time':
        d[k] = True
    elif k == 'robot_base_frame':
        d[k] = 'base_link'
    elif k == 'odom_topic':
        d[k] = '/odom'
    elif k == 'scan' and isinstance(v, dict) and 'topic' in v:
        v['topic'] = '/scan_nav'   # scan + predicted positions of moving people
        v['raytrace_max_range'] = 12.0
        v['obstacle_max_range'] = 10.0
    elif k == 'max_vel_x':
        d[k] = VMAX
    elif k == 'max_vel_y':
        d[k] = 0.0
    elif k == 'max_vel_theta':
        d[k] = WMAX
    elif k == 'max_speed_xy':
        d[k] = VMAX
    elif k == 'max_velocity':
        d[k] = [VMAX, 0.0, WMAX]
    elif k == 'min_velocity':
        d[k] = [-0.2, 0.0, -WMAX]
    elif k == 'xy_goal_tolerance':
        d[k] = 0.3
    elif k == 'yaw_goal_tolerance':
        d[k] = 6.3
    elif k == 'allow_unknown':
        d[k] = True
    elif k == 'tolerance' and isinstance(v, (int, float)):
        d[k] = 0.6


walk(n, patch)
# costmaps: use the lidar scan only, global costmap follows the SLAM map
for cm in ('local_costmap', 'global_costmap'):
    c = n[cm][cm]['ros__parameters']
    c.pop('robot_radius', None)
    c['footprint'] = ('[[0.31, 0.19], [0.31, -0.19], [-0.31, -0.19], [-0.31, 0.19]]' if LITE3 else '[[0.46, 0.30], [0.46, -0.30], [-0.46, -0.30], [-0.46, 0.30]]')
    c['resolution'] = 0.05 if cm == 'local_costmap' else 0.05
g = n['global_costmap']['global_costmap']['ros__parameters']
# global costmap = the robot's own lidar map (static layer, everything seen so far) + live scan obstacles. With the scan alone
# (rolling window) walls and boxes seen earlier were cleared again, and the planner sent the robot through a box into a dead end.
g.update(rolling_window=False, resolution=0.05, global_frame='map', update_frequency=2.0, publish_frequency=1.0,
         plugins=['static_layer', 'obstacle_layer', 'inflation_layer'], track_unknown_space=False, map_topic=MAPT)
g['static_layer'] = dict(plugin='nav2_costmap_2d::StaticLayer', map_topic=MAPT, map_subscribe_transient_local=True,
                         subscribe_to_updates=False, enabled=True)
g['lethal_cost_threshold'] = 65
# plan only through gaps the walking robot fits comfortably: +0.10 m padding (0.58 m minimum passage for the Lite3); a 0.56 m
# slot beside the stairs was planned through and the follower then stopped in it ('collision ahead')
g['footprint_padding'] = 0.10 if LITE3 else 0.05
l = n['local_costmap']['local_costmap']['ros__parameters']
l.update(update_frequency=5.0, publish_frequency=2.0, track_unknown_space=False)
# path follower: Regulated Pure Pursuit instead of DWB. DWB samples many small velocities, and the SDK walking
# policy does not move below ~0.1 m/s, so DWB plans that the robot never executes ended in 'stuck'.
# RPP follows the path at a steady speed, never commands less than the policy's dead zone, and turns in place first.
cs = n['controller_server']['ros__parameters']
cs['controller_frequency'] = 20.0
cs['FollowPath'] = dict(
    plugin='nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController',
    desired_linear_vel=VDES, lookahead_dist=0.8, min_lookahead_dist=0.5, max_lookahead_dist=1.3, lookahead_time=1.6,
    use_velocity_scaled_lookahead_dist=True, transform_tolerance=0.3,
    min_approach_linear_velocity=0.12, approach_velocity_scaling_dist=0.6,
    use_collision_detection=True, max_allowed_time_to_collision_up_to_carrot=0.8,
    use_regulated_linear_velocity_scaling=True, use_cost_regulated_linear_velocity_scaling=True,
    regulated_linear_scaling_min_radius=0.9, regulated_linear_scaling_min_speed=0.15,
    cost_scaling_dist=0.5, cost_scaling_gain=1.0, inflation_cost_scaling_factor=3.0,
    use_rotate_to_heading=True, rotate_to_heading_angular_vel=WMAX - 0.05, rotate_to_heading_min_angle=0.7,
    max_angular_accel=1.6, allow_reversing=False, max_robot_pose_search_dist=10.0, use_interpolation=True)
pc = cs.get('progress_checker', {})
pc.update(required_movement_radius=0.3, movement_time_allowance=15.0)
gc = cs.get('general_goal_checker', {})
gc.update(xy_goal_tolerance=0.3, yaw_goal_tolerance=6.3, stateful=True)
yaml.safe_dump(n, open(OUT + '/nav2_m20.yaml', 'w'))
print('wrote', OUT)

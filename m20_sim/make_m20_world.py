#!/usr/bin/env python3
"""Builds a Gazebo Sim (Harmonic) model of the DeepRobotics M20 from the official URDF/meshes and the FYP arena world.
Usage: python3 make_m20_world.py [out_dir]   (default ~/m20_sim_out)
Locomotion is abstracted: legs are fixed in the standing pose, the body is driven by a planar velocity controller
(vx, vy, wz, like the real /rl_deploy/cmd_vel interface). Sensors: front/rear lidar, front/rear wide camera,
4-camera 360 ring + thermal camera on top, overhead surveillance camera, three people."""
import math
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'sil_integration'))
sys.path.insert(0, HERE)
import fyp_cfg as cfg
import make_fyp_world as mw
import terrain as T

# the M20 lidar is ~0.7 m above ground: obstacles must be taller than that or the lidar sees over them
cfg.ARENA['wall_h'] = 1.8
cfg.BOX_H = 1.2
cfg.CYL_H = 1.4
cfg.ARENA.update(x0=T.ARENA[0], y0=T.ARENA[1], x1=T.ARENA[2], y1=T.ARENA[3], wall_h=2.4)   # big building; walls tall enough for the lidar from the first floor
cfg.BOXES = list(T.BOXES)
cfg.CYLS = list(T.CYLS)
cfg.PEOPLE = {}          # the person is a physical model driven by human_sim.py (random walk, yields to the robot)
cfg.CAM = dict(x=0.0, y=-9.0, z=17.0, roll=0.0, pitch=1.08, yaw=math.pi / 2, hfov=1.25, width=1280, height=960)
cfg.ACTOR_Z = 1.0   # the walking-person mesh origin is at its hips: lift so the feet stand on the floor

URDF_DIR = os.environ.get('M20_URDF_DIR', os.path.expanduser('~/deep_robotics_model/M20/urdf'))
ROBOT = os.environ.get('ROBOT', 'lite3')     # lite3 (default) | m20
LITE3_DIR = os.environ.get('LITE3_DIR', os.path.expanduser('~/lite3_mjcf'))   # copy of Lite3_sdk_deploy/Lite3_description/lite3_mjcf + policy.onnx
STAND_Z = 0.57          # nominal body height (legs slightly bent)
GROUND_Z = 0.59          # wheel centre is 0.5 below base_link, wheel radius 0.09
LIDAR_Z = 0.11           # lidars raised above the thin body so the mesh does not block the beams in simulation
RING_Z = 0.22
WALK_DAE = os.environ.get('WALK_DAE_SRC', 'file:///usr/share/gazebo-11/media/models/walk.dae')


def rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def tf(xyz, rpy):
    m = np.eye(4)
    m[:3, :3] = rpy_to_mat(*rpy)
    m[:3, 3] = xyz
    return m


def mat_to_pose(m):
    R = m[:3, :3]
    pitch = -math.asin(max(-1, min(1, R[2, 0])))
    if abs(R[2, 0]) < 0.999999:
        roll, yaw = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return '%.5f %.5f %.5f %.5f %.5f %.5f' % (m[0, 3], m[1, 3], m[2, 3], roll, pitch, yaw)


def vec(s):
    return [float(v) for v in s.split()]


def link_poses(root):
    """pose of every link relative to base_link with all joints at zero (standing pose)."""
    poses = {'base_link': np.eye(4)}
    joints = [(j.find('parent').get('link'), j.find('child').get('link'), tf(vec(j.find('origin').get('xyz')), vec(j.find('origin').get('rpy'))))
              for j in root.findall('joint')]
    changed = True
    while changed:
        changed = False
        for p, c, t in joints:
            if p in poses and c not in poses:
                poses[c] = poses[p] @ t
                changed = True
    return poses


def sensor_cam(name, topic, frame, pose, hfov, w=640, h=480, rate=10):
    return ('<sensor name="%s" type="camera"><pose>%s</pose><always_on>1</always_on><update_rate>%d</update_rate><topic>%s</topic>'
            '<gz_frame_id>%s</gz_frame_id><camera><horizontal_fov>%s</horizontal_fov><image><width>%d</width><height>%d</height>'
            '<format>R8G8B8</format></image><clip><near>0.05</near><far>40</far></clip></camera></sensor>'
            % (name, pose, rate, topic, frame, hfov, w, h))


def sensor_lidar(name, topic, frame, pose, half_fov=1.745, samples=400):
    return ('<sensor name="%s" type="gpu_lidar"><pose>%s</pose><always_on>1</always_on><update_rate>10</update_rate><topic>%s</topic>'
            '<gz_frame_id>%s</gz_frame_id><lidar><scan><horizontal><samples>%d</samples><resolution>1</resolution>'
            '<min_angle>%.4f</min_angle><max_angle>%.4f</max_angle></horizontal><vertical><samples>1</samples><min_angle>0</min_angle><max_angle>0</max_angle></vertical></scan>'
            '<range><min>0.2</min><max>15.0</max><resolution>0.01</resolution></range></lidar></sensor>'
            % (name, pose, topic, frame, samples, -half_fov, half_fov))


ACT = ('hipx', 'hipy', 'knee')
PHYS = os.environ.get('M20_PHYSICS') == '1'   # 1 = dynamic robot driven by the DeepRobotics RL policy (SDK); 0 = kinematic body
INERTIA_FLOOR = 1e-5 if PHYS else 0.02    # keeps the joint servos numerically stable in the physics step
GROUND_MU = os.environ.get('GROUND_MU', '1')   # test knob
# physics step: the Lite3 needs 0.5 ms -- at 2 ms the DART contact solution let it sag 5 cm and it hardly stepped (tested against the SDK's MuJoCo model)
STEP = float(os.environ.get('SIM_STEP', (0.0005 if ROBOT == 'lite3' else 0.002) if PHYS else 0.004))


def urdf_joints(root):
    out = {}
    for j in root.findall('joint'):
        lim = j.find('limit')
        ax = j.find('axis')
        out[j.get('name')] = dict(type=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'),
                                  axis=ax.get('xyz') if ax is not None else '0 0 1',
                                  lo=float(lim.get('lower')) if lim is not None and lim.get('lower') else -1e16,
                                  hi=float(lim.get('upper')) if lim is not None and lim.get('upper') else 1e16,
                                  effort=float(lim.get('effort')) if lim is not None and lim.get('effort') else 20.0,
                                  vel=float(lim.get('velocity')) if lim is not None and lim.get('velocity') else 20.0)
    return out


def joint_names():
    root = ET.parse(os.path.join(URDF_DIR, 'M20.urdf')).getroot()
    return [n for n, j in urdf_joints(root).items() if j['type'] != 'fixed']


def inertial_xml(link):
    i = link.find('inertial')
    if i is None:
        return '<inertial><mass>0.5</mass><inertia><ixx>0.02</ixx><iyy>0.02</iyy><izz>0.02</izz></inertia></inertial>'
    o = i.find('origin')
    xyz = o.get('xyz') if o is not None else '0 0 0'
    ine = i.find('inertia')
    f = lambda k: max(float(ine.get(k)), INERTIA_FLOOR)
    return ('<inertial><pose>%s 0 0 0</pose><mass>%s</mass><inertia><ixx>%.5f</ixx><iyy>%.5f</iyy><izz>%.5f</izz></inertia></inertial>'
            % (xyz, i.find('mass').get('value'), f('ixx'), f('iyy'), f('izz')))


def model_sdf(mesh_dir):
    """Articulated M20: one SDF link per moving URDF link (hip-x, hip-y, knee, wheel x 4 legs) joined by revolute joints that
    are driven by position / velocity controllers. The body (base_link) is moved kinematically; legs and wheels have no collision."""
    root = ET.parse(os.path.join(URDF_DIR, 'M20.urdf')).getroot()
    poses = link_poses(root)
    joints = urdf_joints(root)
    links = {l.get('name'): l for l in root.findall('link')}
    owner = {'base_link': 'base_link'}
    for _ in range(8):
        for jn, j in joints.items():
            if j['parent'] in owner and j['child'] not in owner:
                owner[j['child']] = j['child'] if j['type'] != 'fixed' else owner[j['parent']]
    vis = {}
    for n, link in links.items():
        v = link.find('visual')
        if v is None or v.find('geometry/mesh') is None or n not in owner:
            continue
        fn = os.path.basename(v.find('geometry/mesh').get('filename'))
        vo = v.find('origin')
        t = np.linalg.inv(poses[owner[n]]) @ poses[n] @ (tf(vec(vo.get('xyz')), vec(vo.get('rpy'))) if vo is not None else np.eye(4))
        shade = '0.55 0.58 0.62 1' if 'wheel' not in n else '0.12 0.12 0.12 1'
        vis.setdefault(owner[n], []).append(
            '<visual name="v_%s"><pose>%s</pose><geometry><mesh><uri>file://%s/%s</uri></mesh></geometry>'
            '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>' % (n, mat_to_pose(t), mesh_dir, fn, shade, shade))
    m = 34.5
    ix, iy, iz = m / 12 * (0.43 ** 2 + 0.57 ** 2), m / 12 * (0.82 ** 2 + 0.57 ** 2), m / 12 * (0.82 ** 2 + 0.43 ** 2)
    if PHYS:
        bi = links['base_link'].find('inertial')
        m = float(bi.find('mass').get('value'))
        ine = bi.find('inertia')
        ix, iy, iz = float(ine.get('ixx')), float(ine.get('iyy')), float(ine.get('izz'))
    sensors = [sensor_lidar('lidar_front', 'lidar_front/scan', 'lidar_front', '0.32028 0 %.3f 0 0 0' % LIDAR_Z),
               sensor_lidar('lidar_rear', 'lidar_rear/scan', 'lidar_rear', '-0.32028 0 %.3f 0 0 3.14159' % LIDAR_Z),
               sensor_cam('cam_front', 'cam_front/image_raw', 'cam_front', '0.37646 0 0.03738 0 0 0', 2.0, rate=5),
               sensor_cam('cam_rear', 'cam_rear/image_raw', 'cam_rear', '-0.37646 0 0.03738 0 0 3.14159', 2.0, rate=5)]
    for nm, yaw in (('camera', 0.0), ('camera_left', 1.5708), ('camera_back', 3.14159), ('camera_right', -1.5708), ('camera_thermal', 0.0)):
        sensors.append(sensor_cam(nm, '%s/image_raw' % nm, nm, '0 0 %.3f 0 0 %s' % (RING_Z, yaw), cfg.CAM_HFOV, cfg.RING_W, cfg.RING_H, rate=6))
    ring = ('<visual name="ring"><pose>0 0 %.3f 0 0 0</pose><geometry><cylinder><radius>0.06</radius><length>0.08</length></cylinder></geometry>'
            '<material><ambient>0.1 0.4 0.8 1</ambient><diffuse>0.1 0.4 0.8 1</diffuse></material></visual>'
            '<visual name="mast"><pose>0 0 %.3f 0 0 0</pose><geometry><cylinder><radius>0.012</radius><length>%.3f</length></cylinder></geometry></visual>'
            % (RING_Z, (0.085 + RING_Z) / 2, RING_Z - 0.085))
    body_col = ('<collision name="c_body"><geometry><box><size>0.80 0.40 0.30</size></box></geometry>'
                '<surface><friction><ode><mu>0.02</mu><mu2>0.02</mu2></ode></friction></surface></collision>')
    gravity = 'true' if PHYS else 'false'
    if PHYS:
        body_col = ('<collision name="c_body"><geometry><box><size>0.75 0.09 0.14</size></box></geometry></collision>'
                    '<collision name="c_body_l"><pose>0 0.045 0 0 1.5708 0</pose><geometry><cylinder><radius>0.07</radius><length>0.75</length></cylinder></geometry></collision>'
                    '<collision name="c_body_r"><pose>0 -0.045 0 0 1.5708 0</pose><geometry><cylinder><radius>0.07</radius><length>0.75</length></cylinder></geometry></collision>')
        sensors.append('<sensor name="imu" type="imu"><always_on>1</always_on><update_rate>200</update_rate><topic>m20/imu</topic><imu/></sensor>')
    parts = ['<link name="base_link"><gravity>' + gravity + '</gravity><inertial><mass>%.2f</mass><inertia><ixx>%.4f</ixx><iyy>%.4f</iyy><izz>%.4f</izz></inertia></inertial>%s%s%s%s</link>'
             % (m, ix, iy, iz, ''.join(vis.get('base_link', [])), body_col, ring, ''.join(sensors))]
    plugins = []
    for jn, j in joints.items():
        if j['type'] == 'fixed':
            continue
        c = j['child']
        wheel = 'wheel' in jn
        wcol = ('<collision name="c_wheel"><pose>0 0 0 1.5708 0 0</pose><geometry><cylinder><radius>0.09</radius><length>0.054</length></cylinder></geometry>'
                '<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>') if (PHYS and wheel) else ''
        parts.append('<link name="%s"><pose>%s</pose><gravity>%s</gravity>%s%s%s</link>' % (c, mat_to_pose(poses[c]), gravity, inertial_xml(links[c]), ''.join(vis.get(c, [])), wcol))
        parts.append('<joint name="%s" type="revolute"><parent>%s</parent><child>%s</child><axis><xyz>%s</xyz><limit><lower>%s</lower><upper>%s</upper>'
                     '<effort>%.1f</effort><velocity>%.1f</velocity></limit><dynamics><damping>%s</damping></dynamics></axis></joint>'
                     % (jn, j['parent'], c, j['axis'], '-1e16' if wheel else j['lo'], '1e16' if wheel else j['hi'], j['effort'], j['vel'], ('0.0' if wheel else '2.0') if PHYS else ('0.02' if wheel else '2.0')))
        # PHYS legs: SDK motor law tau = 80*(q_goal - q) + 2*(0 - dq). The P part is the position controller (d_gain 0),
        # the D part is the joint's own viscous damping (2.0), which the physics engine applies implicitly at every step.
        # A d_gain in the gz PID would differentiate the step in q_goal every 20 ms and kick the legs (the shaking).
        if wheel:
            if PHYS:   # SDK: wheel torque = kd * (goal velocity - velocity), kd = 0.6, limited to the wheel motor torque
                plugins.append('<plugin filename="gz-sim-joint-controller-system" name="gz::sim::systems::JointController"><joint_name>%s</joint_name>'
                               '<topic>/m20/jcmd/%s</topic><use_force_commands>true</use_force_commands><p_gain>0.6</p_gain><i_gain>0</i_gain><d_gain>0</d_gain>'
                               '<cmd_max>%.1f</cmd_max><cmd_min>-%.1f</cmd_min></plugin>' % (jn, jn, j['effort'], j['effort']))
            else:
                plugins.append('<plugin filename="gz-sim-joint-controller-system" name="gz::sim::systems::JointController"><joint_name>%s</joint_name>'
                               '<topic>/m20/jcmd/%s</topic><use_velocity_commands>true</use_velocity_commands></plugin>' % (jn, jn))
        else:
            plugins.append('<plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController"><joint_name>%s</joint_name>'
                           '<topic>/m20/jcmd/%s</topic><p_gain>%d</p_gain><i_gain>0</i_gain><d_gain>%d</d_gain><cmd_max>%.1f</cmd_max><cmd_min>-%.1f</cmd_min></plugin>'
                           % (jn, jn, 80 if PHYS else 60, 0 if PHYS else 4, j['effort'], j['effort']))
    plugins.append('<plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher"><topic>/m20/joint_states_gz</topic></plugin>')
    if not PHYS:
        plugins.append('<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"><topic>/m20/cmd_vel</topic></plugin>')
    plugins.append('<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_frame>odom</odom_frame>'
                   '<robot_base_frame>base_link</robot_base_frame><odom_publish_frequency>50</odom_publish_frequency><dimensions>3</dimensions>'
                   '<odom_topic>/m20/odometry</odom_topic></plugin>')
    return ('<?xml version="1.0"?><sdf version="1.9"><model name="m20"><pose>%.3f %.3f %.3f 0 0 %.4f</pose>%s%s</model></sdf>'
            % (cfg.ROBOT_START[0], cfg.ROBOT_START[1], 0.61 if PHYS else STAND_Z, cfg.ROBOT_START[2], ''.join(parts), ''.join(plugins)))


def building_xml():
    """first-floor slab, staircase with side walls and edge rails (solid for the lidar at both heights)."""
    def b(name, x0, x1, y0, y1, z0, z1, color):
        return ('<link name="%s"><pose>%.3f %.3f %.3f 0 0 0</pose><collision name="c"><geometry><box><size>%.3f %.3f %.3f</size></box></geometry></collision>'
                '<visual name="v"><geometry><box><size>%.3f %.3f %.3f</size></box></geometry><material><ambient>%s 1</ambient><diffuse>%s 1</diffuse></material></visual></link>'
                % (name, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, x1 - x0, y1 - y0, z1 - z0, x1 - x0, y1 - y0, z1 - z0, color, color))
    P, S = T.PLATFORM, T.STAIRS
    out = [b('floor1', P['x0'], P['x1'], P['y0'], P['y1'], 0.0, P['h'], '0.75 0.70 0.55')]
    dz = S['h'] / S['n']
    for k in range(1, S['n'] + 1):
        ys = S['y_top'] - (S['n'] - k + 1) * S['tread']
        out.append(b('step_%d' % k, S['x0'], S['x1'], ys, S['y_top'], 0.0, k * dz, '0.55 0.50 0.42' if k % 2 else '0.62 0.57 0.48'))
    out.append(b('stair_wall_w', S['x0'] - 0.06, S['x0'], T.STAIR_Y0, S['y_top'], 0.0, 1.4, '0.6 0.28 0.22'))
    out.append(b('stair_wall_e', S['x1'], S['x1'] + 0.06, T.STAIR_Y0, S['y_top'], 0.0, 1.4, '0.6 0.28 0.22'))
    top = P['h'] + 1.0
    out.append(b('rail_w', P['x0'] - 0.05, P['x0'], P['y0'], P['y1'], P['h'], top, '0.6 0.28 0.22'))
    out.append(b('rail_s1', P['x0'], S['x0'] - 0.06, P['y0'] - 0.05, P['y0'], P['h'], top, '0.6 0.28 0.22'))
    out.append(b('rail_s2', S['x1'] + 0.06, P['x1'], P['y0'] - 0.05, P['y0'], P['h'], top, '0.6 0.28 0.22'))
    G = T.GATE
    a = cfg.ARENA
    for i, (x0, x1, y) in enumerate(T.PARTS):
        out.append(b('part_%d' % i, x0, x1, y - G['thick'] / 2, y + G['thick'] / 2, 0.0, 2.0, '0.6 0.28 0.22'))
    for i, (x, y0, y1) in enumerate(T.VWALLS):
        out.append(b('vwall_%d' % i, x - T.T_WALL / 2, x + T.T_WALL / 2, y0, y1, 0.0, 2.0, '0.6 0.28 0.22'))
    out.append(b('lintel', G['cx'] - G['half'], G['cx'] + G['half'], G['y'] - G['thick'] / 2, G['y'] + G['thick'] / 2, G['clear_lo'], G['clear_hi'], '0.9 0.7 0.1'))
    return ''.join(out)


def world_sdf(model_uri):
    actors = ('<model name="person"><pose>-5.5 2.0 0 0 0 0</pose><link name="base"><gravity>false</gravity>'
              '<inertial><mass>70</mass><inertia><ixx>10</ixx><iyy>10</iyy><izz>2</izz></inertia></inertial>'
              '<collision name="c"><pose>0 0 0.85 0 0 0</pose><geometry><cylinder><radius>0.3</radius><length>1.7</length></cylinder></geometry></collision>'
              '<visual name="body"><pose>0 0 1.0 0 0 0</pose><geometry><mesh><uri>%s</uri></mesh></geometry></visual></link>'
              '<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"><topic>/person/cmd_vel</topic></plugin>'
              '<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_frame>person_odom</odom_frame>'
              '<robot_base_frame>person</robot_base_frame><odom_publish_frequency>20</odom_publish_frequency><dimensions>3</dimensions>'
              '<odom_topic>/person/odometry</odom_topic></plugin></model>' % WALK_DAE)
    c = cfg.CAM
    cam = ('<model name="surveillance_camera"><static>true</static><pose>%s %s %s %s %s %s</pose><link name="link">'
           '<visual name="body"><geometry><box><size>0.15 0.1 0.1</size></box></geometry></visual>%s</link></model>'
           % (c['x'], c['y'], c['z'], c['roll'], c['pitch'], c['yaw'],
              sensor_cam('surveillance_cam', 'surveillance_camera/image_raw', 'surveillance_camera', '0 0 0 0 0 0', c['hfov'], c['width'], c['height'], rate=4)))
    sys_ = ''.join('<plugin filename="%s" name="%s"%s' % (f, n, (extra if extra else '/>')) for f, n, extra in [
        ('gz-sim-physics-system', 'gz::sim::systems::Physics', None),
        ('gz-sim-user-commands-system', 'gz::sim::systems::UserCommands', None),
        ('gz-sim-scene-broadcaster-system', 'gz::sim::systems::SceneBroadcaster', None),
        ('gz-sim-imu-system', 'gz::sim::systems::Imu', None),
        ('gz-sim-sensors-system', 'gz::sim::systems::Sensors', '><render_engine>ogre2</render_engine></plugin>')])
    return ('<?xml version="1.0"?><sdf version="1.9"><world name="fyp_world">'
            '<physics name="p" type="dart"><max_step_size>%s</max_step_size><real_time_factor>1.0</real_time_factor></physics>%s'
            '<scene><ambient>0.5 0.5 0.5 1</ambient><background>0.7 0.8 0.9 1</background><shadows>false</shadows></scene>'
            '<light name="sun" type="directional"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse>'
            '<specular>0.2 0.2 0.2 1</specular><direction>-0.5 0.1 -0.9</direction></light>'
            '<model name="ground_plane"><static>true</static><link name="link"><collision name="c"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>'
            '<surface><friction><ode><mu>GMU</mu><mu2>GMU</mu2></ode></friction></surface></collision><visual name="v"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>'
            '<material><ambient>0.85 0.85 0.85 1</ambient><diffuse>0.85 0.85 0.85 1</diffuse></material></visual></link></model>'
            '%s%s%s<include><uri>%s</uri></include></world></sdf>\n' % (STEP, sys_, mw.arena_xml().replace('</model>', building_xml() + '</model>'), cam, actors, model_uri)).replace('GMU', GROUND_MU)


def lower_arms(d, angle=1.3):
    """the classic walking-person mesh is in a T-pose: rotate every vertex weighted to an arm joint about the shoulder so the arms hang down."""
    ctrl = re.search(r'<controller.*?</controller>', d, re.S).group(0)
    names = re.search(r'<Name_array[^>]*>([^<]*)</Name_array>', ctrl).group(1).split()
    wts = np.array(re.search(r'<float_array id="[^"]*weights-array" count="\d+">([^<]*)<', ctrl).group(1).split(), float)
    vc = np.array(re.search(r'<vcount>([^<]*)</vcount>', ctrl).group(1).split(), int)
    vv = np.array(re.search(r'<v>([^<]*)</v>', ctrl).group(1).split(), int)
    n = len(vc)
    pos_m = re.search(r'(<float_array id="_6-mesh-positions-array" count="\d+">)([^<]*)(<)', d)
    nrm_m = re.search(r'(<float_array id="_6-mesh-normals-array" count="\d+">)([^<]*)(<)', d)
    P = np.array(pos_m.group(2).split(), float).reshape(-1, 3)
    N = np.array(nrm_m.group(2).split(), float).reshape(-1, 3) if nrm_m else None
    if len(P) != n:
        return d
    jw = np.zeros((n, len(names)))
    k = 0
    for i in range(n):
        for _ in range(vc[i]):
            jw[i, vv[k]] += wts[vv[k + 1]]
            k += 2
    idx = lambda *ns: [names.index(x) for x in ns if x in names]
    left = idx('LeftArm', 'LeftForeArm', 'LeftHand', 'LeftFingerBase', 'LeftHandIndex1', 'LThumb')
    right = idx('RightArm', 'RightForeArm', 'RightHand', 'RightFingerBase', 'RightHandIndex1', 'RThumb')
    dom = jw.argmax(1)
    up = P[dom == idx('Head')[0]].mean(0) - P[np.isin(dom, idx('LeftUpLeg', 'RightUpLeg'))].mean(0)
    up /= np.linalg.norm(up)
    torso = P[np.isin(dom, idx('Spine', 'Spine1', 'LowerBack', 'Hips'))].mean(0)
    for side in (left, right):
        a = jw[:, side].sum(1)
        A = a > 0.5
        dv = P[A].mean(0) - torso
        dv -= up * dv.dot(up)
        dv /= np.linalg.norm(dv)
        pivot = P[A][np.argmin(P[A].dot(dv))]
        ax = np.cross(up, dv)
        for arr in (P, N):
            if arr is None:
                continue
            base = arr - (pivot if arr is P else 0)
            th = (angle * a)[:, None]
            kx = np.cross(ax, base)
            rot = base * np.cos(th) + kx * np.sin(th) + ax * (base.dot(ax))[:, None] * (1 - np.cos(th))
            m = a > 0.02
            arr[m] = rot[m] + (pivot if arr is P else 0)
    d = d.replace(pos_m.group(0), pos_m.group(1) + ' '.join('%.6g' % v for v in P.flatten()) + pos_m.group(3), 1)
    if N is not None:
        d = d.replace(nrm_m.group(0), nrm_m.group(1) + ' '.join('%.6g' % v for v in N.flatten()) + nrm_m.group(3), 1)
    return d


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/m20_sim_out')
    os.makedirs(out + '/meshes', exist_ok=True)
    if ROBOT == 'm20':
        for f in os.listdir(URDF_DIR + '/meshes'):
            shutil.copy(os.path.join(URDF_DIR, 'meshes', f), out + '/meshes/')
    else:
        for f in ('torso.STL', 'hip.STL', 'thigh.STL', 'shank.STL'):
            shutil.copy(os.path.join(LITE3_DIR, 'meshes', f), out + '/meshes/')
    os.makedirs(out + '/m20', exist_ok=True)
    # gz-sim draws the classic walking-person mesh upside-down; flip it back (rotate 180 deg about X, lift by body height)
    global WALK_DAE
    src = WALK_DAE.replace('file://', '')
    if os.path.exists(src):
        d = lower_arms(open(src).read())
        d = d.replace('<translate sid="location">0 0 0</translate>', '<translate sid="location">0 0 1.7</translate>', 1)
        d = d.replace('<rotate sid="rotationX">1 0 0 0</rotate>', '<rotate sid="rotationX">1 0 0 180</rotate>', 1)
        open(out + '/walk_fixed.dae', 'w').write(d)
        WALK_DAE = 'file://' + out + '/walk_fixed.dae'
    if ROBOT == 'm20':
        sdf, name = model_sdf(out + '/meshes'), 'm20'
    else:
        import lite3_model
        sdf, name = lite3_model.model_sdf(os.path.join(LITE3_DIR, 'mjcf', 'Lite3.xml'), out + '/meshes', cfg.ROBOT_START, [], sensor_cam, sensor_lidar, cfg), 'lite3'
    open(out + '/m20/model.sdf', 'w').write(sdf)
    open(out + '/m20/model.config', 'w').write('<?xml version="1.0"?><model><name>%s</name><version>1.0</version><sdf version="1.9">model.sdf</sdf></model>' % name)
    open(out + '/m20_world.sdf', 'w').write(world_sdf('file://' + out + '/m20'))
    mw.map_files(out)
    print('written', out)


if __name__ == '__main__':
    main()

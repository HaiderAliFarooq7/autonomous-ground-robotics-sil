#!/usr/bin/env python3
"""Gazebo (SDF) model of the DeepRobotics Lite3 built from the SDK's own MuJoCo model (Lite3_description/lite3_mjcf/mjcf/Lite3.xml):
same bodies, masses, inertias, joint axes/limits, 0.022 m foot spheres. Motors follow the SDK motor law
tau = kp (q_goal - q) + kd (0 - dq) with the RL gains kp 30 / kd 1: the P part is a position controller per joint (d_gain 0),
the D part is the joint's viscous damping (applied implicitly by the physics engine). Torque limit 30 N m (MJCF ctrlrange).
Joint names are lower-case (fl_hipx_joint ...) so the rest of the stack keeps its topic names."""
import os
import xml.etree.ElementTree as ET

KP, KD, TAU = 30, 1.0, 30.0
LIDAR_Z = 0.09           # lidar on top of the body (Lite3 LiDAR version)
RING_Z = 0.20            # 360 camera ring on a short mast
FOOT_MU = float(os.environ.get('LITE3_FOOT_MU', '1.0'))   # foot friction (test knob)
SPAWN_Z = 0.46           # spawned just above the ground; the controllers fold the legs, it settles, then the SDK stand-up raises it to 0.30 m


def jname(n):
    return n.replace('HipX', 'hipx').replace('HipY', 'hipy').replace('Knee', 'knee').lower()


def mjcf_tree(path):
    root = ET.parse(path).getroot()
    meshes = {m.get('name'): (m.get('file'), m.get('scale', '1 1 1')) for m in root.iter('mesh')}
    torso = root.find('.//body[@name="TORSO"]')
    return torso, meshes


def inertial(b, extra_mass=0.0):
    i = b.find('inertial')
    d = [max(float(v), 1e-6) for v in i.get('diaginertia').split()]
    return ('<inertial><pose>%s 0 0 0</pose><mass>%.4f</mass><inertia><ixx>%.7f</ixx><iyy>%.7f</iyy><izz>%.7f</izz></inertia></inertial>'
            % (i.get('pos'), float(i.get('mass')) + extra_mass, d[0], d[1], d[2]))


def mesh_visual(name, mesh, meshes, mesh_dir, color):
    f, scale = meshes[mesh]
    return ('<visual name="v_%s"><geometry><mesh><uri>file://%s/%s</uri><scale>%s</scale></mesh></geometry>'
            '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>' % (name, mesh_dir, os.path.basename(f), scale, color, color))


def model_sdf(mjcf, mesh_dir, start, extra_sensors, sensor_cam, sensor_lidar, cfg):
    torso, meshes = mjcf_tree(mjcf)
    grey, dark, orange = '0.80 0.80 0.82 1', '0.18 0.18 0.20 1', '0.95 0.55 0.10 1'
    links, joints, plugins = [], [], []
    sensors = [sensor_lidar('lidar_front', 'lidar_front/scan', 'lidar_front', '0.20 0 %.3f 0 0 0' % LIDAR_Z),
               sensor_lidar('lidar_rear', 'lidar_rear/scan', 'lidar_rear', '-0.20 0 %.3f 0 0 3.14159' % LIDAR_Z),
               sensor_cam('cam_front', 'cam_front/image_raw', 'cam_front', '0.28 0 0.02 0 0 0', 2.0, rate=5),
               sensor_cam('cam_rear', 'cam_rear/image_raw', 'cam_rear', '-0.28 0 0.02 0 0 3.14159', 2.0, rate=5),
               '<sensor name="imu" type="imu"><always_on>1</always_on><update_rate>200</update_rate><topic>m20/imu</topic><imu/></sensor>']
    for nm, yaw in (('camera', 0.0), ('camera_left', 1.5708), ('camera_back', 3.14159), ('camera_right', -1.5708), ('camera_thermal', 0.0)):
        sensors.append(sensor_cam(nm, '%s/image_raw' % nm, nm, '0 0 %.3f 0 0 %s' % (RING_Z, yaw), cfg.CAM_HFOV, cfg.RING_W, cfg.RING_H, rate=6))
    top = ('<visual name="ring"><pose>0 0 %.3f 0 0 0</pose><geometry><cylinder><radius>0.045</radius><length>0.06</length></cylinder></geometry>'
           '<material><ambient>0.1 0.4 0.8 1</ambient><diffuse>0.1 0.4 0.8 1</diffuse></material></visual>'
           '<visual name="mast"><pose>0 0 %.3f 0 0 0</pose><geometry><cylinder><radius>0.010</radius><length>%.3f</length></cylinder></geometry></visual>'
           '<visual name="lidar_f"><pose>0.20 0 %.3f 0 0 0</pose><geometry><cylinder><radius>0.035</radius><length>0.04</length></cylinder></geometry>'
           '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>'
           '<visual name="lidar_r"><pose>-0.20 0 %.3f 0 0 0</pose><geometry><cylinder><radius>0.035</radius><length>0.04</length></cylinder></geometry>'
           '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>'
           % (RING_Z, (0.07 + RING_Z) / 2, RING_Z - 0.07, LIDAR_Z - 0.02, dark, dark, LIDAR_Z - 0.02, dark, dark))
    body_col = ('<collision name="c_torso"><pose>0.005 0 0.01 0 0 0</pose><geometry><box><size>0.52 0.20 0.12</size></box></geometry></collision>')
    links.append('<link name="base_link">%s%s%s%s%s</link>' % (
        inertial(torso), mesh_visual('torso', 'torso.STL', meshes, mesh_dir, grey), body_col, top, ''.join(sensors + extra_sensors)))

    def walk(body, parent_link, parent_pose):
        for b in body.findall('body'):
            j = b.find('joint')
            pos = [float(v) for v in b.get('pos').split()]
            pose = [parent_pose[k] + pos[k] for k in range(3)]       # all MJCF body quats are identity
            if j is None:                                            # foot: merged into the shank as its contact sphere
                continue
            name = b.get('name').lower()
            foot = b.find('body')
            fcol = ''
            fmass = 0.0
            if foot is not None and foot.find('joint') is None:
                fp = foot.get('pos')
                fmass = float(foot.find('inertial').get('mass'))
                fcol = ('<collision name="c_foot"><pose>%s 0 0 0</pose><geometry><sphere><radius>0.022</radius></sphere></geometry>'
                        '<surface><friction><ode><mu>%.2f</mu><mu2>%.2f</mu2></ode></friction></surface></collision>'
                        '<visual name="v_foot"><pose>%s 0 0 0</pose><geometry><sphere><radius>0.022</radius></sphere></geometry>'
                        '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>' % (fp, FOOT_MU, FOOT_MU, fp, dark, dark))
            vis = ''.join(mesh_visual(name, g.get('mesh'), meshes, mesh_dir, orange if 'thigh' in name else (dark if 'shank' in name else grey))
                          for g in b.findall('geom') if g.get('type') == 'mesh' and 'visual' in g.get('name', '').lower())
            col = ''
            if 'thigh' in name:
                col = '<collision name="c_thigh"><pose>0 %s -0.09 0 0 0</pose><geometry><box><size>0.05 0.035 0.20</size></box></geometry></collision>' % ('-0.02' if name.startswith(('fl', 'hl')) else '0.02')
            elif 'shank' in name:
                col = '<collision name="c_shank"><pose>0.004 0 -0.10 0 0 0</pose><geometry><box><size>0.03 0.025 0.18</size></box></geometry></collision>'
            links.append('<link name="%s"><pose>%.5f %.5f %.5f 0 0 0</pose>%s%s%s%s</link>' % (name, pose[0], pose[1], pose[2], inertial(b, fmass), vis, col, fcol))
            lo, hi = [float(v) for v in j.get('range').split()]
            jn = jname(j.get('name'))
            joints.append('<joint name="%s" type="revolute"><parent>%s</parent><child>%s</child><axis><xyz>%s</xyz>'
                          '<limit><lower>%.3f</lower><upper>%.3f</upper><effort>%.1f</effort><velocity>30</velocity></limit>'
                          '<dynamics><damping>%.2f</damping></dynamics></axis></joint>' % (jn, parent_link, name, j.get('axis'), lo, hi, TAU, KD))
            plugins.append('<plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController"><joint_name>%s</joint_name>'
                           '<topic>/m20/jcmd/%s</topic><p_gain>%d</p_gain><i_gain>0</i_gain><d_gain>0</d_gain><cmd_max>%.1f</cmd_max><cmd_min>-%.1f</cmd_min>'
                           '<initial_position>%.3f</initial_position></plugin>' % (jn, jn, KP, TAU, TAU, {'hipx': 0.0, 'hipy': -1.355, 'knee': 2.549}[jn.split('_')[1]]))
            walk(b, name, pose)

    walk(torso, 'base_link', [0.0, 0.0, 0.0])
    plugins.append('<plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher"><topic>/m20/joint_states_gz</topic><update_rate>250</update_rate></plugin>')
    plugins.append('<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher"><odom_frame>odom</odom_frame>'
                   '<robot_base_frame>base_link</robot_base_frame><odom_publish_frequency>50</odom_publish_frequency><dimensions>3</dimensions>'
                   '<odom_topic>/m20/odometry</odom_topic></plugin>')
    return ('<?xml version="1.0"?><sdf version="1.9"><model name="lite3"><pose>%.3f %.3f %.3f 0 0 %.4f</pose>%s%s%s</model></sdf>'
            % (start[0], start[1], SPAWN_Z, start[2], ''.join(links), ''.join(joints), ''.join(plugins)))

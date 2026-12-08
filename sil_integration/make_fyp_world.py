#!/usr/bin/env python3
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fyp_cfg as cfg

STOCK_ROBOT = '/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_burger/model.sdf'
OUT_DIR = os.path.expanduser('~/sil_integration')


def box_link(name, cx, cy, sx, sy, h, color):
    return ('<link name="%s"><pose>%.3f %.3f %.3f 0 0 0</pose>'
            '<collision name="c"><geometry><box><size>%.3f %.3f %.3f</size></box></geometry></collision>'
            '<visual name="v"><geometry><box><size>%.3f %.3f %.3f</size></box></geometry>'
            '<material><ambient>%s 1</ambient><diffuse>%s 1</diffuse></material></visual></link>'
            % (name, cx, cy, h / 2, sx, sy, h, sx, sy, h, color, color))


def cyl_link(name, cx, cy, r, h, color):
    return ('<link name="%s"><pose>%.3f %.3f %.3f 0 0 0</pose>'
            '<collision name="c"><geometry><cylinder><radius>%.3f</radius><length>%.3f</length></cylinder></geometry></collision>'
            '<visual name="v"><geometry><cylinder><radius>%.3f</radius><length>%.3f</length></cylinder></geometry>'
            '<material><ambient>%s 1</ambient><diffuse>%s 1</diffuse></material></visual></link>'
            % (name, cx, cy, h / 2, r, h, r, h, color, color))


def arena_xml():
    a = cfg.ARENA
    w, h = a['wall'], a['wall_h']
    lx = a['x1'] - a['x0'] + w
    ly = a['y1'] - a['y0'] + w
    cx = (a['x0'] + a['x1']) / 2.0
    cy = (a['y0'] + a['y1']) / 2.0
    wc = '0.6 0.28 0.22'
    links = [box_link('wall_s', cx, a['y0'], lx, w, h, wc), box_link('wall_n', cx, a['y1'], lx, w, h, wc),
             box_link('wall_w', a['x0'], cy, w, ly, h, wc), box_link('wall_e', a['x1'], cy, w, ly, h, wc)]
    for i, (x, y, sx, sy) in enumerate(cfg.BOXES):
        links.append(box_link('box_%d' % i, x, y, sx, sy, getattr(cfg, 'BOX_H', 0.5), '0.2 0.5 0.8'))
    for i, (x, y, r) in enumerate(cfg.CYLS):
        links.append(cyl_link('column_%d' % i, x, y, r, getattr(cfg, 'CYL_H', 0.8), '0.3 0.7 0.3'))
    return '<model name="arena"><static>true</static>%s</model>' % ''.join(links)


def camera_xml():
    c = cfg.CAM
    return ('<model name="surveillance_camera"><static>true</static>'
            '<pose>%s %s %s %s %s %s</pose><link name="link">'
            '<visual name="body"><geometry><box><size>0.15 0.1 0.1</size></box></geometry></visual>'
            '<sensor name="surveillance_cam" type="camera"><always_on>true</always_on><visualize>false</visualize>'
            '<update_rate>10</update_rate><camera><horizontal_fov>%s</horizontal_fov>'
            '<image><width>%s</width><height>%s</height><format>R8G8B8</format></image>'
            '<clip><near>0.1</near><far>40</far></clip></camera>'
            '<plugin name="surveillance_camera_plugin" filename="libgazebo_ros_camera.so">'
            '<camera_name>surveillance_camera</camera_name><frame_name>surveillance_camera_link</frame_name>'
            '</plugin></sensor></link></model>'
            % (c['x'], c['y'], c['z'], c['roll'], c['pitch'], c['yaw'], c['hfov'], c['width'], c['height']))


def actor_xml(name, stops, speed):
    n = len(stops)

    def hd(a, b):
        return math.atan2(b[1] - a[1], b[0] - a[0])
    wps = []
    t = 0.0
    wps.append((t, stops[0][0], stops[0][1], hd(stops[0], stops[1 % n])))
    for i in range(n):
        a, b = stops[i], stops[(i + 1) % n]
        h = hd(a, b)
        t += math.hypot(b[0] - a[0], b[1] - a[1]) / (speed[i] if isinstance(speed, (list, tuple)) else speed)
        wps.append((t, b[0], b[1], h))
        if b[2] > 0:
            t += b[2]
            wps.append((t, b[0], b[1], h))
        t += 0.5
        wps.append((t, b[0], b[1], hd(b, stops[(i + 2) % n])))
    pts = ''.join('<waypoint><time>%.2f</time><pose>%.3f %.3f %.3f %.5f 0 %.4f</pose></waypoint>' % (w[0], w[1], w[2], cfg.ACTOR_Z, getattr(cfg, 'ACTOR_ROLL', 0.0), w[3]) for w in wps)
    return ('<actor name="%s"><skin><filename>walk.dae</filename><scale>1.0</scale></skin>'
            '<animation name="walking"><filename>walk.dae</filename><scale>1.0</scale><interpolate_x>true</interpolate_x></animation>'
            '<script><loop>true</loop><delay_start>0.0</delay_start><auto_start>true</auto_start>'
            '<trajectory id="0" type="walking">%s</trajectory></script></actor>' % (name, pts)), t


def world_text():
    actors = ''.join(actor_xml(k, v['stops'], v['speed'])[0] for k, v in cfg.PEOPLE.items())
    return ('<?xml version="1.0" ?>\n<sdf version="1.6"><world name="fyp_world">'
            '<physics type="ode"><max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor>'
            '<real_time_update_rate>1000</real_time_update_rate></physics>'
            '<scene><ambient>0.5 0.5 0.5 1</ambient><background>0.7 0.8 0.9 1</background><shadows>false</shadows></scene>'
            '<plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so"><ros><namespace>/gazebo</namespace></ros><update_rate>10.0</update_rate></plugin>'
            '<gui><camera name="user_camera"><pose>0 -11 10 0 0.75 1.5708</pose></camera></gui>'
            '<light name="sun" type="directional"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>'
            '<diffuse>0.8 0.8 0.8 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.5 0.1 -0.9</direction></light>'
            '<model name="ground_plane"><static>true</static><link name="link">'
            '<collision name="collision"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>'
            '<surface><friction><ode><mu>100</mu><mu2>50</mu2></ode></friction></surface></collision>'
            '<visual name="visual"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>'
            '<material><ambient>0.85 0.85 0.85 1</ambient><diffuse>0.85 0.85 0.85 1</diffuse></material></visual>'
            '</link></model>%s%s%s</world></sdf>\n' % (arena_xml(), camera_xml(), actors))


def cam_sensor(name, yaw):
    return ('<sensor name="%s_sensor" type="camera"><pose>0 0 0 0 0 %.4f</pose><always_on>true</always_on>'
            '<update_rate>10</update_rate><visualize>false</visualize><camera><horizontal_fov>%s</horizontal_fov>'
            '<image><width>%d</width><height>%d</height><format>R8G8B8</format></image>'
            '<clip><near>0.05</near><far>30</far></clip></camera>'
            '<plugin name="%s_plugin" filename="libgazebo_ros_camera.so"><camera_name>%s</camera_name>'
            '<frame_name>%s_optical</frame_name></plugin></sensor>' % (name, yaw, cfg.CAM_HFOV, cfg.RING_W, cfg.RING_H, name, name, name))


def robot_text(src):
    text = open(src).read()
    if '<link name="base_link">' not in text:
        raise SystemExit('base_link not found in ' + src)
    sensors = ''.join(cam_sensor(n, y) for n, y in [('camera', 0.0), ('camera_right', -1.5708),
                                                    ('camera_back', 3.1416), ('camera_left', 1.5708),
                                                    ('camera_thermal', 0.0)])
    ring = ('<link name="camera_ring_link"><pose>-0.032 0 0.27 0 0 0</pose>'
            '<inertial><mass>0.02</mass><inertia><ixx>1e-5</ixx><ixy>0</ixy><ixz>0</ixz><iyy>1e-5</iyy><iyz>0</iyz><izz>1e-5</izz></inertia></inertial>'
            '<visual name="pole"><pose>0 0 -0.06 0 0 0</pose><geometry><cylinder><radius>0.01</radius><length>0.08</length></cylinder></geometry>'
            '<material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>'
            '<visual name="head"><geometry><cylinder><radius>0.04</radius><length>0.05</length></cylinder></geometry>'
            '<material><ambient>1 0.5 0 1</ambient><diffuse>1 0.5 0 1</diffuse></material></visual>%s</link>'
            '<joint name="camera_ring_joint" type="fixed"><parent>base_link</parent><child>camera_ring_link</child></joint>'
            % sensors)
    k = text.rfind('</model>')
    return text[:k] + ring + text[k:]


def map_files(out_dir):
    a, res, pad = cfg.ARENA, cfg.MAP_RES, cfg.MAP_PAD
    x0, x1 = a['x0'] - pad, a['x1'] + pad
    y0, y1 = a['y0'] - pad, a['y1'] + pad
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y1 - (np.arange(h) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    t = a['wall'] / 2.0
    img = np.full((h, w), 205, dtype=np.uint8)
    inside = (X > a['x0'] + t) & (X < a['x1'] - t) & (Y > a['y0'] + t) & (Y < a['y1'] - t)
    img[inside] = 254
    band = (X >= a['x0'] - t) & (X <= a['x1'] + t) & (Y >= a['y0'] - t) & (Y <= a['y1'] + t) & ~inside
    img[band] = 0
    for cx, cy, sx, sy in cfg.BOXES:
        img[(np.abs(X - cx) <= sx / 2) & (np.abs(Y - cy) <= sy / 2)] = 0
    for cx, cy, r in cfg.CYLS:
        img[np.hypot(X - cx, Y - cy) <= r] = 0
    pgm = os.path.join(out_dir, 'fyp_map.pgm')
    with open(pgm, 'wb') as f:
        f.write(b'P5\n%d %d\n255\n' % (w, h))
        f.write(img.tobytes())
    with open(os.path.join(out_dir, 'fyp_map.yaml'), 'w') as f:
        f.write('image: fyp_map.pgm\nmode: trinary\nresolution: %s\norigin: [%.3f, %.3f, 0]\nnegate: 0\n'
                'occupied_thresh: 0.65\nfree_thresh: 0.25\n' % (res, x0, y0))
    return pgm


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT_DIR
    src = sys.argv[2] if len(sys.argv) > 2 else STOCK_ROBOT
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'fyp_world.world'), 'w').write(world_text())
    open(os.path.join(out, 'fyp_robot.sdf'), 'w').write(robot_text(src))
    map_files(out)
    for k, v in cfg.PEOPLE.items():
        print(k, 'cycle %.1f s' % actor_xml(k, v['stops'], v['speed'])[1])
    print('wrote fyp_world.world, fyp_robot.sdf, fyp_map.pgm/yaml in', out)


if __name__ == '__main__':
    main()

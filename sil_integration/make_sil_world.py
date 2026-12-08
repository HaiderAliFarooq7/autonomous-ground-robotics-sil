#!/usr/bin/env python3
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sil_logic as sl

STOCK = '/opt/ros/humble/share/turtlebot3_gazebo/worlds/turtlebot3_world.world'
OUT = os.path.expanduser('~/sil_integration/sil_world.world')

c = sl.CAM
ax, ay = sl.START_POINT
bx, by = sl.STOP_POINT
cx, cy = sl.VIA_POINT

CAMERA = """
    <model name="surveillance_camera">
      <static>true</static>
      <pose>%(x)s %(y)s %(z)s %(roll)s %(pitch)s %(yaw)s</pose>
      <link name="link">
        <visual name="body">
          <geometry><box><size>0.12 0.08 0.08</size></box></geometry>
        </visual>
        <sensor name="surveillance_cam" type="camera">
          <always_on>true</always_on>
          <visualize>false</visualize>
          <update_rate>10</update_rate>
          <camera>
            <horizontal_fov>%(hfov)s</horizontal_fov>
            <image><width>%(width)s</width><height>%(height)s</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>30</far></clip>
          </camera>
          <plugin name="surveillance_camera_plugin" filename="libgazebo_ros_camera.so">
            <camera_name>surveillance_camera</camera_name>
            <frame_name>surveillance_camera_link</frame_name>
          </plugin>
        </sensor>
      </link>
    </model>
""" % c

ACTOR = """
    <actor name="person_actor">
      <skin>
        <filename>walk.dae</filename>
        <scale>1.0</scale>
      </skin>
      <animation name="walking">
        <filename>walk.dae</filename>
        <scale>1.0</scale>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <delay_start>0.0</delay_start>
        <auto_start>true</auto_start>
        <trajectory id="0" type="walking">
          <waypoint><time>0</time><pose>%(ax)s %(ay)s 1.0 0 0 0</pose></waypoint>
          <waypoint><time>4</time><pose>%(cx)s %(cy)s 1.0 0 0 0</pose></waypoint>
          <waypoint><time>4.5</time><pose>%(cx)s %(cy)s 1.0 0 0 1.5708</pose></waypoint>
          <waypoint><time>8.5</time><pose>%(bx)s %(by)s 1.0 0 0 1.5708</pose></waypoint>
          <waypoint><time>98</time><pose>%(bx)s %(by)s 1.0 0 0 1.5708</pose></waypoint>
          <waypoint><time>98.5</time><pose>%(bx)s %(by)s 1.0 0 0 -1.5708</pose></waypoint>
          <waypoint><time>102.5</time><pose>%(cx)s %(cy)s 1.0 0 0 -1.5708</pose></waypoint>
          <waypoint><time>103</time><pose>%(cx)s %(cy)s 1.0 0 0 3.1416</pose></waypoint>
          <waypoint><time>107</time><pose>%(ax)s %(ay)s 1.0 0 0 3.1416</pose></waypoint>
          <waypoint><time>107.5</time><pose>%(ax)s %(ay)s 1.0 0 0 0</pose></waypoint>
        </trajectory>
      </script>
    </actor>
""" % dict(ax=ax, ay=ay, bx=bx, by=by, cx=cx, cy=cy)


GROUND = '''<model name="ground_plane"><static>true</static><link name="link">
      <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        <surface><friction><ode><mu>100</mu><mu2>50</mu2></ode></friction></surface></collision>
      <visual name="visual"><cast_shadows>false</cast_shadows><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        <material><ambient>0.8 0.8 0.8 1</ambient><diffuse>0.8 0.8 0.8 1</diffuse></material></visual>
    </link></model>'''
SUN = '''<light name="sun" type="directional"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.5 0.1 -0.9</direction></light>'''


def inline_models(text):
    text = re.sub(r'<include>\s*<uri>model://ground_plane</uri>\s*</include>', GROUND, text)
    text = re.sub(r'<include>\s*<uri>model://sun</uri>\s*</include>', SUN, text)
    return text


def build(src, out):
    text = inline_models(open(src).read())
    idx = text.rfind('</world>')
    if idx < 0:
        raise SystemExit('no </world> in ' + src)
    new = text[:idx] + CAMERA + ACTOR + text[idx:]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        f.write(new)
    return out


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else STOCK
    out = sys.argv[2] if len(sys.argv) > 2 else OUT
    print('wrote', build(src, out))

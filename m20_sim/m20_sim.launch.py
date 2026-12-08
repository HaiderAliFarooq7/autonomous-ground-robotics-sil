import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

OUT = os.path.expanduser('~/m20_sim_out')
HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('map_odom', default_value='true'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', OUT),
        ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', OUT + '/m20_world.sdf'], output='screen'),
        ExecuteProcess(cmd=['gz', 'sim', '-g'], output='screen', condition=IfCondition(LaunchConfiguration('gui'))),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': HERE + '/bridge.yaml'}]),
        ExecuteProcess(cmd=['python3', HERE + '/clock_relay.py'], output='screen'),
        ExecuteProcess(
            cmd=['python3', HERE + '/odom_tf.py', '--ros-args', '-p', 'use_sim_time:=true', '-p', ['publish_map_odom:=', LaunchConfiguration('map_odom')]], output='screen'),
        ExecuteProcess(cmd=['python3', HERE + '/scan_merger.py', '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
    ])

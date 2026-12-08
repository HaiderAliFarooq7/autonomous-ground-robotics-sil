import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.abspath(__file__))


def node(script, name, extra=()):
    cmd = ['python3', '-u', os.path.join(HERE, script), '--ros-args', '-r', '__node:=' + name,
           '-p', 'use_sim_time:=true']
    for k in extra:
        cmd += ['-p', [k + ':=', LaunchConfiguration(k)]]
    return ExecuteProcess(cmd=cmd, output='screen')


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='pid'),
        DeclareLaunchArgument('planner', default_value='astar'),
        DeclareLaunchArgument('map_yaml', default_value='~/turtlebot3_world_map.yaml'),
        node('planner_node.py', 'ia_star_planner', ['planner', 'map_yaml']),
        node('smoother_node.py', 'path_smoother', ['map_yaml']),
        node('controller_node.py', 'tb3_mpc_controller', ['controller']),
    ])

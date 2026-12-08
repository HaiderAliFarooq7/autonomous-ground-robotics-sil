# Control track (planner, smoother, controller) for the TurtleBot3 SIL project

What it does: takes a goal on /goal_pose, plans a collision-free path on the saved map,
smooths it, and drives the robot with PID or LTV-MPC. Output goes to /cmd_vel_nav_smoothed
(twist_mux then forwards it to /cmd_vel).

Needs: ROS 2 Humble, nav2_bringup, nav2_map_server, nav2_amcl, twist_mux, turtlebot3_gazebo,
python3 numpy, scipy, matplotlib, pillow. No other installs.

Folders
  tb3mil/   algorithms (grid map, A*, path memory, pruner, B-spline, PID, LTV-MPC, robot model)
  sil/      ROS 2 nodes and launch file (planner_node, smoother_node, controller_node)
  tools/    stress_test.py, run_trials.py, show_each.py, test_follower.py
  config/   my_nav2_params.yaml, twist_mux.yaml, turtlebot3_world_map.yaml/.pgm

Run (one terminal each, Gazebo first)
  T1  export TURTLEBOT3_MODEL=burger
      ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
  T2  ros2 launch nav2_bringup localization_launch.py map:=$HOME/tb3_loop/config/turtlebot3_world_map.yaml use_sim_time:=true params_file:=$HOME/tb3_loop/config/my_nav2_params.yaml
  T3  ros2 run twist_mux twist_mux --ros-args --params-file ~/tb3_loop/config/twist_mux.yaml -r cmd_vel_out:=/cmd_vel
  T4  ros2 launch ~/tb3_loop/sil/custom_nav.launch.py controller:=pid planner:=astar map_yaml:=~/tb3_loop/config/turtlebot3_world_map.yaml
  T5  ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped "{header: {frame_id: map}, pose: {pose: {position: {x: -2.0, y: -0.5}, orientation: {w: 1.0}}}}"
      (wait 10 s)
      ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: -0.51, y: -0.72}, orientation: {w: 1.0}}}"

Expected in T4: "Planning...", "Smoothed path...", "new path...", then "GOAL REACHED: error 0.0xx m".

Options: controller:=pid|mpc   planner:=astar|memory   map_yaml:=<path to map yaml>
Status topic: /tb3_loop/status (String "done,<error m>,<seconds>")

Python-only check (no ROS needed): python3 run_mil.py --map config/turtlebot3_world_map.yaml

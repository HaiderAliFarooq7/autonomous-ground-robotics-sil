#!/usr/bin/env bash
for p in controller_node.py planner_node.py smoother_node.py metrics_logger.py check_camera.py panorama_360.py person_goal_node.py dashboard_node.py robot_perception.py lidar_mapper_node.py survey_node.py trial_batch.py calibrate_camera.py twist_mux nav2_amcl nav2_map_server nav2_lifecycle_manager gzserver gzclient robot_state_publisher spawn_entity "ros2 launch" "ros2 run"; do
  pkill -9 -f "$p" 2>/dev/null
done
for pid in $(pgrep -f "bringup.sh|batch.sh"); do [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ] && kill -9 $pid 2>/dev/null; done
sleep 3

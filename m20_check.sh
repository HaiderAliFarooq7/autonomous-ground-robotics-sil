#!/usr/bin/env bash
# bash ~/m20_check.sh  -> starts the M20 sim headless, tests sensors and motion, writes IMP\m20_proof
source /opt/ros/humble/setup.bash
IMP=/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP; O=$IMP/m20_proof; mkdir -p $O
SI=$HOME/sil_integration; M=$HOME/m20_sim
bash $HOME/cleanup.sh
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
python3 $M/make_m20_world.py $HOME/m20_sim_out > $O/make.log 2>&1 || { cat $O/make.log; exit 1; }
ros2 launch $M/m20_sim.launch.py gui:=false > $O/sim.log 2>&1 &
sleep 45
echo "== topics"; ros2 topic list | grep -E "scan|image_raw|odom|clock" 
for t in /odom /scan /lidar_front/scan /camera/image_raw /cam_front/image_raw /surveillance_camera/image_raw; do echo "== $t"; timeout 8 ros2 topic hz $t 2>&1 | tail -2; done
python3 $M/grab_images.py $O /camera/image_raw /camera_left/image_raw /camera_back/image_raw /camera_right/image_raw /cam_front/image_raw /cam_rear/image_raw /surveillance_camera/image_raw /camera_thermal/image_raw
echo "== pose before"; timeout 5 ros2 topic echo /odom --once --field pose.pose.position
echo "== forward 0.3 m/s for 3 s"; timeout 4 ros2 topic pub -r 20 /cmd_vel_safe geometry_msgs/msg/Twist "{linear: {x: 0.3}}" > /dev/null; timeout 5 ros2 topic echo /odom --once --field pose.pose.position
echo "== sideways 0.3 m/s for 3 s"; timeout 4 ros2 topic pub -r 20 /cmd_vel_safe geometry_msgs/msg/Twist "{linear: {y: 0.3}}" > /dev/null; timeout 5 ros2 topic echo /odom --once --field pose.pose.position
echo "== turn 0.5 rad/s for 3 s"; timeout 4 ros2 topic pub -r 20 /cmd_vel_safe geometry_msgs/msg/Twist "{angular: {z: 0.5}}" > /dev/null; timeout 5 ros2 topic echo /odom --once --field pose.pose.orientation
echo "== forward again after turn (tests body vs world frame)"; timeout 4 ros2 topic pub -r 20 /cmd_vel_safe geometry_msgs/msg/Twist "{linear: {x: 0.3}}" > /dev/null; timeout 5 ros2 topic echo /odom --once --field pose.pose.position
echo "== tf"; timeout 6 ros2 run tf2_ros tf2_echo odom base_link 2>&1 | head -6
grep -i -E "error|fail" $O/sim.log | head -15
pkill -9 -f "gz sim"; pkill -9 -f parameter_bridge; pkill -f m20_sim.launch; bash $HOME/cleanup.sh
echo done

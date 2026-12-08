#!/usr/bin/env bash
# bash ~/bringup.sh [mpc|pid] [astar|memory]     env: GUI=true|false  DEV=0|cpu  CALIBRATE=1  PANO=1 (Ahad's own 4-cam YOLO too)
source $HOME/common.sh "$@"
start_sim $GUI
timeout 60 python3 $SI/check_camera.py $LOG/camera_check.png > $LOG/check_camera.log 2>&1
if [ "${CALIBRATE:-0}" = "1" ]; then
  echo "calibrating overhead camera against Gazebo ground truth (about 1-2 min)..."
  python3 $SI/calibrate_camera.py --device $DEV --out $SI/calib.json 2>&1 | tee $LOG/calibrate.log
  cp $SI/calib.json $RES/calib.json 2>/dev/null
fi
start_nav $CTRL $PLAN
start_dashboard $CTRL
run log python3 $SI/metrics_logger.py --ros-args -p use_sim_time:=true -p label:=${CTRL}_${PLAN} -p out_dir:=$LOG
run percep python3 $SI/robot_perception.py --ros-args -p use_sim_time:=true -p device:=$DEV
if [ "${PANO:-0}" = "1" ]; then YOLO_DEVICE=$DEV run pano python3 $H/cv_ahad/m20_gazebo/scripts/panorama_360.py --ros-args -p use_sim_time:=true; fi
python3 $SI/person_goal_node.py --ros-args -p use_sim_time:=true -p map_yaml:=$MAP -p device:=$DEV -p save_dir:=$LOG -p map_dx:=-0.29 -p map_dy:=0.14 2>&1 | tee $LOG/vision.log
bash $H/cleanup.sh

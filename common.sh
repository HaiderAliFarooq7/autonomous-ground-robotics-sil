# shared start-up for bringup.sh and batch.sh (sourced)
CTRL=${1:-mpc}
PLAN=${2:-astar}
GUI=${GUI:-true}
DEV=${DEV:-0}
H=$HOME
IMP=/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP
if [ -d $IMP ]; then LOG=$IMP/logs/$(date +%Y%m%d_%H%M%S); RES=$IMP/results; MAPS=$IMP/maps; else LOG=$H/sil_logs/$(date +%Y%m%d_%H%M%S); RES=$H/sil_integration/results; MAPS=$H/maps; fi
mkdir -p $LOG $RES $MAPS
bash $H/cleanup.sh
source /opt/ros/humble/setup.bash
export TURTLEBOT3_MODEL=burger
export GAZEBO_MODEL_DATABASE_URI=""
MAP=$H/sil_integration/fyp_map.yaml
SI=$H/sil_integration
pids=()
run() { name=$1; shift; "$@" > $LOG/$name.log 2>&1 & pids+=($!); echo "started $name"; }
trap 'echo stopping; bash $H/cleanup.sh; exit' INT TERM
python3 $SI/make_fyp_world.py > $LOG/make_world.log 2>&1 || { cat $LOG/make_world.log; exit 1; }

start_sim() {   # $1 = gui true/false
  run sim ros2 launch $SI/sim.launch.py gui:=$1
  sleep 30
  ok=0
  for i in $(seq 1 30); do
    if timeout 6 ros2 topic echo /scan --once > /dev/null 2>&1; then ok=1; break; fi
    sleep 3
  done
  if [ $ok = 0 ]; then echo "ERROR: robot did not spawn (no /scan). See $LOG/sim.log"; bash $H/cleanup.sh; exit 1; fi
  echo "robot spawned"
  run amcl ros2 launch nav2_bringup localization_launch.py map:=$MAP use_sim_time:=true params_file:=$H/tb3_loop/config/my_nav2_params.yaml
  sleep 10
  run mux ros2 run twist_mux twist_mux --ros-args --params-file $H/tb3_loop/config/twist_mux.yaml -r cmd_vel_out:=/cmd_vel
  for i in 1 2 3; do
    ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped "{header: {frame_id: map}, pose: {pose: {position: {x: -4.2, y: 0.6}, orientation: {w: 1.0}}}}" > /dev/null 2>&1
    sleep 3
  done
}
start_nav() {   # $1 controller $2 planner
  run nav ros2 launch $H/tb3_loop/sil/custom_nav.launch.py controller:=$1 planner:=$2 map_yaml:=$MAP
  sleep 5
}
start_dashboard() {
  run mapper python3 $SI/lidar_mapper_node.py --ros-args -p use_sim_time:=true -p truth_yaml:=$MAP -p save_dir:=$MAPS
  run survey python3 $SI/survey_node.py --ros-args -p use_sim_time:=true
  run dash python3 $SI/dashboard_node.py --ros-args -p use_sim_time:=true -p map_yaml:=$MAP -p loc_file:=$MAPS/locations.json -p results_dir:=$RES -p controller:=$1
  echo "DASHBOARD: open http://localhost:8080 in your Windows browser"
}

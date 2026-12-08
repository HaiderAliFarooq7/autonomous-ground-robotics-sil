#!/usr/bin/env bash
# Full M20 simulation: Gazebo Harmonic + SLAM + Nav2 + 360 camera/AI + dashboard + Quest VR page
#   GUI=true|false  AI=1|0  bash ~/m20_bringup.sh
#   The robot (DeepRobotics Lite3 by default, ROBOT=m20 for the M20) is driven by its SDK walking policy (policy.onnx) in physics.
PHYS=1; export M20_PHYSICS=$PHYS; export ROBOT=${ROBOT:-lite3};   # ROBOT=lite3 (default) or m20
 GUI=${GUI:-false}; AI=${AI:-1}; DEV=${DEV:-0}; SLAM=${SLAM:-0}   # SLAM=1 uses slam_toolbox instead of the odom-based mapper
H=$HOME; M=$H/m20_sim; SI=$H/sil_integration; OUT=$H/m20_sim_out
IMP=/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP
if [ -d $IMP ]; then LOG=$IMP/logs/m20_$(date +%H%M%S); MAPS=$IMP/maps; else LOG=$H/m20_logs; MAPS=$H/maps; fi
mkdir -p $LOG $MAPS
source /opt/ros/humble/setup.bash
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export M20_URDF_DIR=$H/deep_robotics_model/M20/urdf
bash $H/cleanup.sh >/dev/null 2>&1
# FastDDS shared-memory transport leaves stale locks after killed runs (nodes then discover each other but receive no data): use UDP only
cat > ~/udp.xml <<'X'
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"><transport_descriptors><transport_descriptor><transport_id>udp</transport_id><type>UDPv4</type></transport_descriptor></transport_descriptors>
<participant profile_name="p" is_default_profile="true"><rtps><userTransports><transport_id>udp</transport_id></userTransports><useBuiltinTransports>false</useBuiltinTransports></rtps></participant></profiles>
X
export FASTRTPS_DEFAULT_PROFILES_FILE=~/udp.xml
rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null
pkill -9 -f "gz sim"; pkill -9 -f parameter_bridge; pkill -9 -f "m20_sim/"; pkill -9 -f "sil_integration/"; pkill -9 -f twist_mux; pkill -9 -f -E "controller_server|planner_server|bt_navigator|behavior_server|smoother_server|waypoint_follower|velocity_smoother|lifecycle_manager|async_slam_toolbox_node|route_server" 2>/dev/null
ros2 daemon stop >/dev/null 2>&1   # a stale CLI daemon makes 'ros2 topic echo' fail (xmlrpc Fault !rclpy.ok)
sleep 2
pids=()
run() { name=$1; shift; "$@" > $LOG/$name.log 2>&1 & pids+=($!); echo "started $name"; }
trap 'echo stopping; bash $H/cleanup.sh >/dev/null 2>&1; pkill -9 -f "gz sim"; pkill -9 -f parameter_bridge; pkill -f "m20_sim/"; pkill -f "sil_integration/"; kill ${pids[@]} 2>/dev/null; exit' INT TERM
python3 $M/make_m20_world.py $OUT > $LOG/make_world.log 2>&1 || { cat $LOG/make_world.log; exit 1; }
MAP_TOPIC=$([ "$SLAM" = 1 ] && echo /map || echo /lidar_map) python3 $M/make_params.py $OUT > $LOG/make_params.log 2>&1 || { cat $LOG/make_params.log; exit 1; }
# self-signed certificate so the Quest browser accepts WebXR (https)
if [ ! -f $MAPS/xr_cert.pem ]; then openssl req -x509 -newkey rsa:2048 -nodes -keyout $MAPS/xr_key.pem -out $MAPS/xr_cert.pem -days 365 -subj "/CN=m20" >/dev/null 2>&1; fi
run sim ros2 launch $M/m20_sim.launch.py gui:=$GUI map_odom:=$([ "$SLAM" = 1 ] && echo false || echo true)
# wait for the merged lidar scan (python instead of the ros2 CLI, whose daemon breaks after killed runs)
ok=0; timeout 160 python3 -c "
import rclpy,sys
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
rclpy.init(); n=Node('wait_scan'); got=[]
n.create_subscription(LaserScan,'/scan',lambda m:got.append(1),qos_profile_sensor_data)
while not got: rclpy.spin_once(n,timeout_sec=0.5)
" && ok=1
[ $ok = 1 ] || { echo "ERROR: no /scan, see $LOG/sim.log"; exit 1; }
echo "robot spawned"
if [ "$SLAM" = 1 ]; then
  run slam ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true slam_params_file:=$OUT/slam_m20.yaml
  MAPT=/map
else
  run mapper python3 $SI/lidar_mapper_node.py --ros-args -p use_sim_time:=true -p x0:=-14.0 -p y0:=-14.0 -p x1:=14.0 -p y1:=14.0 -p frame:=map -p save_dir:=$MAPS
  MAPT=/lidar_map
fi
sleep 5
run tracker python3 $M/human_tracker.py --ros-args -p use_sim_time:=true
run nav ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true params_file:=$OUT/nav2_m20.yaml autostart:=true
sleep 20
cat > $OUT/mux.yaml <<EOT
twist_mux:
  ros__parameters:
    use_sim_time: true
    topics:
      navigation: {topic: cmd_vel, timeout: 0.5, priority: 10}
      teleop: {topic: cmd_vel_teleop, timeout: 0.5, priority: 100}
EOT
run mux ros2 run twist_mux twist_mux --ros-args --params-file $OUT/mux.yaml -r cmd_vel_out:=/cmd_vel_mux
run guardian python3 $M/m20_guardian.py --ros-args -p use_sim_time:=true -p battery_drain:=${BATTERY_DRAIN:-1.0}
run watchdog python3 $M/cmd_watchdog.py --ros-args -p use_sim_time:=true -p in_topic:=/cmd_vel_guarded
if [ -x ~/llm/ollama/bin/ollama ]; then     # Ollama with its own CUDA libraries: Qwen runs on the GPU (~1.2 GB VRAM)
  pgrep -f 'ollama serve' >/dev/null || run ollama env OLLAMA_MODELS=$HOME/llm/ollama_models OLLAMA_HOST=127.0.0.1:11434 ~/llm/ollama/bin/ollama serve
  run llm python3 $M/m20_llm.py --ros-args -p use_sim_time:=true -p api:=ollama -p url:=http://127.0.0.1:11434 -p model:=${LLM_MODEL:-qwen-m20}
else                                         # fallback: llama.cpp CPU build
  LLS=$(find ~/llm -name llama-server -type f -not -path '*/cuda/*' 2>/dev/null | head -1); GGUF=$(ls ~/llm/*.gguf 2>/dev/null | head -1)
  if [ -n "$LLS" ] && [ -n "$GGUF" ]; then
    run qwen env LD_LIBRARY_PATH=$(dirname $LLS):$LD_LIBRARY_PATH $LLS -m $GGUF --host 127.0.0.1 --port 8081 -t 6 -c 4096 --log-disable
    run llm python3 $M/m20_llm.py --ros-args -p use_sim_time:=true -p api:=openai -p url:=http://127.0.0.1:8081
  fi
fi
run human python3 $M/human_sim.py --ros-args -p use_sim_time:=true
if [ "$ROBOT" = m20 ]; then run policy python3 $M/m20_policy.py --ros-args -p use_sim_time:=true; else run policy python3 $M/lite3_policy.py --ros-args -p use_sim_time:=true; fi
run overhead python3 $SI/overhead_view.py --ros-args -p use_sim_time:=true -p device:=$DEV
if [ "$AI" = 1 ]; then run perception python3 $SI/robot_perception.py --ros-args -p use_sim_time:=true -p device:=$DEV; fi
BOUNDS="-p bounds:=[-9.2,-6.2,9.2,6.2]"   # simulated room limits; leave empty on the real robot
run brain python3 $M/m20_brain.py --ros-args -p use_sim_time:=true -p loc_file:=$MAPS/locations.json -p map_dir:=$MAPS -p map_topic:=$MAPT $BOUNDS
run dash python3 $SI/dashboard_node.py --ros-args -p use_sim_time:=true -p loc_file:=$MAPS/locations.json -p results_dir:=$IMP/results -p base_frame:=base_link -p m20:=true -p cert:=$MAPS/xr_cert.pem -p key:=$MAPS/xr_key.pem
echo "READY. Dashboard: http://localhost:8080   Quest: https://<laptop-ip>:8443/xr"
wait

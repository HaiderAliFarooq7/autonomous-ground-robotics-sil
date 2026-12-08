#!/usr/bin/env bash
# bash ~/m20_selftest.sh : starts the full M20 stack, explores, tests teleop/commands, saves evidence to IMP\m20_proof
source /opt/ros/humble/setup.bash
IMP=/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP; O=$IMP/m20_proof/full; mkdir -p $O
GUI=false bash ~/m20_bringup.sh > $O/bringup.log 2>&1 &
BP=$!
for i in $(seq 1 60); do grep -q READY $O/bringup.log && break; sleep 3; done
sleep 15
say() { ros2 topic pub --once /m20/command std_msgs/msg/String "{data: '$1'}" >/dev/null 2>&1; }
echo "== nav topic"; cat $IMP/logs/m20_*/navtopic.txt 2>/dev/null | tail -8
echo "== lifecycle"; for n in controller_server planner_server bt_navigator; do echo -n "$n: "; timeout 8 ros2 lifecycle get /$n 2>&1 | head -1; done
echo "== tf map->base_link"; timeout 8 ros2 run tf2_ros tf2_echo map base_link 2>&1 | grep -m1 Translation
echo "== scan near field"; python3 ~/m20_sim/scan_near.py 2>&1 | tail -3
echo "== chain"; ros2 topic list | grep -E "cmd_vel"; for tp in /cmd_vel_teleop /cmd_vel_mux /cmd_vel_safe; do echo -n "$tp pubs: "; ros2 topic info $tp 2>/dev/null | grep -E "Publisher count|Subscription count" | tr '\n' ' '; echo; done
echo "== teleop via dashboard"
curl -s -XPOST localhost:8080/api/teleop -d '{"vx":0.3,"vy":0,"wz":0}' >/dev/null; sleep 0.3
(for i in $(seq 1 30); do curl -s -XPOST localhost:8080/api/teleop -d '{"vx":0.3,"vy":0,"wz":0}' >/dev/null; sleep 0.1; done) &
TP=$!
sleep 1; timeout 3 ros2 topic echo /cmd_vel_safe --once --field linear; timeout 3 ros2 topic echo /cmd_vel_mux --once --field linear; wait $TP
for i in 1 2 3 4 5 6; do curl -s -XPOST localhost:8080/api/teleop -d '{"vx":0.3,"vy":0,"wz":0}' >/dev/null; sleep 0.2; done
timeout 4 ros2 topic echo /odom --once --field twist.twist.linear; sleep 1
echo "after release:"; timeout 4 ros2 topic echo /odom --once --field twist.twist.linear
echo "== explore"; say explore
for i in $(seq 1 24); do sleep 10; echo -n "t=$((i*10)) "; timeout 4 ros2 topic echo /m20/state --once --field data 2>/dev/null | head -1; done
timeout 4 ros2 topic echo /m20/reply --once --field data 2>/dev/null
curl -s localhost:8080/state.json | python3 -c "import sys,json;d=json.load(sys.stdin);print('robot',d.get('robot'),'kpi',d.get('kpi'));print('events',[e for e in d.get('events',[])][-8:])"
curl -s -o $O/lidar_map.png localhost:8080/map/lidar.png; curl -s -o $O/pano.jpg localhost:8080/snap/pano.jpg; curl -s -o $O/annotated.jpg localhost:8080/snap/overhead.jpg
echo "== save place + goto + home"; say "save place start"; sleep 2; say "go home"; sleep 20
timeout 4 ros2 topic echo /m20/state --once --field data
echo "== follow test (is a person visible?)"; timeout 5 ros2 topic echo /fyp/detections_360 --once --field data
say "follow me"; sleep 30; timeout 4 ros2 topic echo /m20/state --once --field data; say stop
cp $IMP/logs/m20_*/brain.log $O/ 2>/dev/null
kill -INT $BP; sleep 5
echo done

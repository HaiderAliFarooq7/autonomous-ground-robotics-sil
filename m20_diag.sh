source /opt/ros/humble/setup.bash
IMP=/mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP
AI=0 GUI=false bash ~/m20_bringup.sh > $IMP/m20_proof/diag_bringup.log 2>&1 &
BP=$!
for i in $(seq 1 60); do grep -q READY $IMP/m20_proof/diag_bringup.log && break; sleep 3; done
sleep 20
python3 ~/m20_sim/scan_dump.py 2>&1 | tail -12
timeout 5 ros2 topic echo /odom --once --field pose.pose
kill -INT $BP; sleep 5; echo done

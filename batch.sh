#!/usr/bin/env bash
# bash ~/batch.sh [N=10]   runs N recorded legs for each of: pid+astar, mpc+astar, pid+memory, mpc+memory
N=${1:-10}
shift
source $HOME/common.sh mpc astar
GUI=${GUI:-false}
start_sim $GUI
start_dashboard batch
rm -f $RES/trials.csv
for s in "pid astar" "mpc astar" "pid memory" "mpc memory"; do
  set -- $s
  echo "=== setting $1 + $2 ==="
  start_nav $1 $2
  python3 $SI/trial_batch.py --controller $1 --planner $2 --n $N --out $RES/trials.csv 2>&1 | tee -a $LOG/trials.log
  for p in controller_node.py planner_node.py smoother_node.py "custom_nav.launch.py"; do pkill -9 -f "$p" 2>/dev/null; done
  sleep 3
done
python3 $SI/trial_report.py $RES 2>&1 | tee $LOG/report.log
cp $RES/trials.csv $RES/summary.* $RES/*.png $LOG/ 2>/dev/null
echo "BATCH COMPLETE"
bash $H/cleanup.sh

#!/usr/bin/env python3
import csv
import glob
import os
import statistics as st
import sys

d = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/sil_logs')
for fn in sorted(glob.glob(os.path.join(d, '**', 'events_*.csv'), recursive=True)):
    rows = list(csv.DictReader(open(fn)))
    reached = [r for r in rows if r['event'] == 'reached']
    goals = [r for r in rows if r['event'] == 'goal']
    fps = [float(r['a']) for r in rows if r['event'] == 'camera_fps']
    err = [float(r['a']) for r in reached if r['a']]
    tt = [float(r['b']) for r in reached]
    pl = [float(r['c']) for r in reached]
    print(os.path.basename(fn))
    print('  goals %d, reached %d' % (len(goals), len(reached)))
    if fps:
        print('  camera fps %.1f' % fps[-1])
    if reached:
        print('  final error m  mean %.3f  max %.3f' % (st.mean(err), max(err)))
        print('  time to reach s mean %.1f' % st.mean(tt))
        print('  path length m  mean %.2f' % st.mean(pl))

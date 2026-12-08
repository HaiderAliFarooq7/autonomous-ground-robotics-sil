#!/usr/bin/env python3
"""Tables + plots from trials.csv -> summary.csv / summary.md / summary.json and PNG plots."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/sil_integration/results')
df = pd.read_csv(os.path.join(d, 'trials.csv'))
order = [k for k in ['pid_astar', 'mpc_astar', 'pid_memory', 'mpc_memory'] if k in set(df.label)] or sorted(set(df.label))
rows = []
for lab in order:
    g = df[df.label == lab]
    ok = g[g.success == 1]
    ci = lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else float('nan')
    rows.append(dict(controller=g.controller.iloc[0], planner=g.planner.iloc[0], n=len(g), success=float(g.success.mean()),
                     time_mean=ok.time_s.mean(), time_std=ok.time_s.std(ddof=1), time_ci95=ci(ok.time_s),
                     err_mean=ok.final_error_m.mean(), err_std=ok.final_error_m.std(ddof=1),
                     xte_mean=ok.xte_rms_m.mean(), xte_std=ok.xte_rms_m.std(ddof=1), xte_ci95=ci(ok.xte_rms_m),
                     len_mean=ok.path_len_m.mean(), minlidar_min=g.min_lidar_m.min()))
S = pd.DataFrame(rows)
S.round(4).to_csv(os.path.join(d, 'summary.csv'), index=False)
with open(os.path.join(d, 'summary.md'), 'w') as f:
    f.write('| Controller | Planner | n | Success | Time s (mean ± sd) | Final error m | Cross-track RMS m | Path m | Closest lidar m |\n|---|---|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write('| %s | %s | %d | %.0f%% | %.1f ± %.1f | %.3f ± %.3f | %.3f ± %.3f | %.2f | %.2f |\n' % (
            r['controller'], r['planner'], r['n'], 100 * r['success'], r['time_mean'], r['time_std'], r['err_mean'], r['err_std'],
            r['xte_mean'], r['xte_std'], r['len_mean'], r['minlidar_min']))
labels = [('%s+%s' % (r['controller'].upper(), r['planner'])) for r in rows]
col = ['#0b8f8a', '#e07a1f', '#7a4be0', '#c93c3c'][:len(rows)]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a_, key, title in zip(ax, ['time_s', 'final_error_m', 'xte_rms_m', 'path_len_m'],
                          ['Time to goal (s)', 'Final position error (m)', 'Cross-track RMS (m)', 'Path length (m)']):
    data = [df[(df.label == l) & (df.success == 1)][key].dropna().values for l in order]
    bp = a_.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color='k'))
    for p, c in zip(bp['boxes'], col):
        p.set_facecolor(c); p.set_alpha(0.55)
    for i, v in enumerate(data):
        a_.scatter(np.random.default_rng(0).normal(i + 1, 0.05, len(v)), v, s=14, color=col[i], zorder=3)
    a_.set_xticklabels(labels, rotation=15, fontsize=8); a_.set_title(title, fontsize=10); a_.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(d, 'trials_boxplots.png'), dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.bar(labels, [100 * r['success'] for r in rows], color=col); ax.set_ylim(0, 105); ax.set_ylabel('Success (%)'); ax.set_title('Goal reached within 150 s')
for i, r in enumerate(rows):
    ax.text(i, 100 * r['success'] + 2, '%d/%d' % (round(r['success'] * r['n']), r['n']), ha='center', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(d, 'trials_success.png'), dpi=130); plt.close(fig)
json.dump(dict(rows=rows, plots=['trials_boxplots.png', 'trials_success.png']), open(os.path.join(d, 'summary.json'), 'w'), indent=1)
print(open(os.path.join(d, 'summary.md')).read())

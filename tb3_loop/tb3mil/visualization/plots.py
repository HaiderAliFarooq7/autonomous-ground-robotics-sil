import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _cells_to_xy(gm, cells):
    return np.array([gm.cell_to_world(*c) for c in cells])


def plot_results(gm, runs, out_png):
    fig = plt.figure(figsize=(15, 9))
    ax_map = fig.add_subplot(2, 2, 1)
    ax_v = fig.add_subplot(2, 2, 2)
    ax_c = fig.add_subplot(2, 2, 3)
    ax_cl = fig.add_subplot(2, 2, 4)
    ext = gm.extent()
    occ = gm.raw if gm.raw is not None else gm.grid
    ax_map.imshow(gm.grid.T, origin='lower', extent=ext, cmap='Greys', alpha=0.25)
    ax_map.imshow(occ.T, origin='lower', extent=ext, cmap='Greys', alpha=0.6)
    first = runs[0]
    for seg in first['runner'].segments:
        p = seg['plan']
        raw = _cells_to_xy(gm, p['raw'])
        pr = _cells_to_xy(gm, p['pruned'])
        ax_map.plot(raw[:, 0], raw[:, 1], color='tab:red', lw=1, label='A* raw' if seg['leg'] == 0 else None)
        ax_map.plot(pr[:, 0], pr[:, 1], 'o--', color='tab:orange', ms=4, lw=1,
                    label='pruned waypoints' if seg['leg'] == 0 else None)
        ax_map.plot(p['traj'][:, 0], p['traj'][:, 1], color='tab:green', lw=1.5,
                    label='B-spline' if seg['leg'] == 0 else None)
    colors = ['tab:blue', 'tab:purple']
    for k, run in enumerate(runs):
        st = np.array(run['runner'].log['state'])
        ax_map.plot(st[:, 0], st[:, 1], color=colors[k], lw=2, label='robot (%s)' % run['name'])
    ax_map.set_aspect('equal')
    ax_map.legend(loc='best', fontsize=8)
    ax_map.set_title('Map, planned paths and robot trajectory')
    ax_map.set_xlabel('x [m]')
    ax_map.set_ylabel('y [m]')
    for k, run in enumerate(runs):
        t = np.array(run['runner'].log['time'])
        st = np.array(run['runner'].log['state'])
        ax_v.plot(t, st[:, 3], color=colors[k], label='v (%s)' % run['name'])
        ax_v.plot(t, st[:, 4], color=colors[k], ls=':', label='omega (%s)' % run['name'])
        ax_c.plot(t, run['metrics']['cross_track'], color=colors[k], label=run['name'])
        ax_cl.plot(t, run['metrics']['clearance'], color=colors[k], label=run['name'])
    ax_v.set_title('Linear and angular velocity')
    ax_v.set_xlabel('time [s]')
    ax_v.legend(fontsize=8)
    ax_c.set_title('Cross-track error')
    ax_c.set_xlabel('time [s]')
    ax_c.set_ylabel('m')
    ax_c.legend(fontsize=8)
    ax_cl.axhline(0.105, color='red', ls='--', lw=1, label='robot radius')
    ax_cl.set_title('Wall clearance')
    ax_cl.set_xlabel('time [s]')
    ax_cl.set_ylabel('m')
    ax_cl.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def animate_run(gm, run, out_gif, stride=4):
    from matplotlib.animation import FuncAnimation, PillowWriter
    st = np.array(run['runner'].log['state'])
    fig, ax = plt.subplots(figsize=(7, 7))
    ext = gm.extent()
    occ = gm.raw if gm.raw is not None else gm.grid
    ax.imshow(occ.T, origin='lower', extent=ext, cmap='Greys', alpha=0.6)
    for seg in run['runner'].segments:
        tr = seg['plan']['traj']
        ax.plot(tr[:, 0], tr[:, 1], color='tab:green', lw=1)
    trail, = ax.plot([], [], color='tab:blue', lw=2)
    body, = ax.plot([], [], 'o', color='tab:red', ms=10)
    head, = ax.plot([], [], '-', color='black', lw=2)
    ax.set_aspect('equal')
    ax.set_title('MIL: %s controller' % run['name'])
    frames = list(range(0, len(st), stride))

    def update(n):
        k = frames[n]
        trail.set_data(st[:k + 1, 0], st[:k + 1, 1])
        body.set_data([st[k, 0]], [st[k, 1]])
        head.set_data([st[k, 0], st[k, 0] + 0.2 * np.cos(st[k, 2])],
                      [st[k, 1], st[k, 1] + 0.2 * np.sin(st[k, 2])])
        return trail, body, head

    ani = FuncAnimation(fig, update, frames=len(frames), blit=True)
    ani.save(out_gif, writer=PillowWriter(fps=20))
    plt.close(fig)

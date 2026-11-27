"""Publication-style offline plots from the saved V1 reference and measurements."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import mujoco
import numpy as np

from environment_diagnostics import box_edges


def plot(directory):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'nero_mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = Path(directory)
    report = json.loads((directory/'run.json').read_text())
    plan = report['parameter_snapshot']['parametric_whip']
    data = np.load(directory/'run.motion.npz', allow_pickle=False)
    recording = np.load(directory/'run.npz', allow_pickle=False)
    model = mujoco.MjModel.from_xml_path(str(directory/'run.scene.xml'))
    time, phases = data['time_s'], plan['phases']
    paths = {}

    def phase_lines(axis):
        for name in ('forward', 'brake', 'hold'):
            axis.axvline(phases[name], color='.5', linewidth=.6, linestyle='--')
        axis.axvspan(phases['forward'], phases['hold'], color='#68a58c', alpha=.1)
        axis.grid(alpha=.2)

    def save(fig, name):
        fig.tight_layout()
        filename = directory/(name+'.png')
        fig.savefig(filename, dpi=160)
        plt.close(fig)
        paths[name] = str(filename.resolve())

    fig, axes = plt.subplots(7, 1, sharex=True, figsize=(11, 13))
    for i, ax in enumerate(axes):
        ax.plot(time, data['target_q'][:, i], color='#b66b32', label='Reference', linewidth=1.3)
        ax.plot(time, data['actual_q'][:, i], color='#28615e', label='Actual', linewidth=.9)
        lo, hi = model.jnt_range[model.joint(f'right_joint{i+1}').id]
        ax.axhline(lo, color='#a12b36', linestyle=':', linewidth=.6)
        ax.axhline(hi, color='#a12b36', linestyle=':', linewidth=.6)
        ax.set_ylabel(f'J{i+1} (rad)'); phase_lines(ax)
    axes[0].legend(loc='best', ncol=2)
    axes[0].set_title('Independent parametric whip: joint tracking and unchanged model limits')
    axes[-1].set_xlabel('Simulation time (s)'); save(fig, 'joints')

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 7))
    for i, ax in enumerate(axes):
        ax.plot(time, data['target_tcp_m'][:, i], label='Reference', color='#b66b32')
        ax.plot(time, data['actual_tcp_m'][:, i], label='Actual', color='#28615e', linewidth=.9)
        ax.set_ylabel(f'{"XYZ"[i]} (m)'); phase_lines(ax)
    axes[0].legend(); axes[0].set_title('TCP world coordinates; dashed lines: forward / brake / hold')
    axes[-1].set_xlabel('Simulation time (s)'); save(fig, 'tcp')

    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection='3d')
    ax.plot(*data['actual_tcp_m'].T, color='#28615e', label='TCP')
    ax.plot(*data['tip_m'].T, color='#b66b32', label='Rope tip')
    for t in (0., phases['forward'], phases['brake'], phases['hold']):
        k = int(np.argmin(abs(recording['times_s']-t)))
        ax.plot(*recording['rope_positions_m'][k].T, alpha=.6, label=f'Rope shape {recording["times_s"][k]:.2f}s')
    cube = data['cube_m'][0]
    starts, ends, _ = box_edges(cube, model.geom_size[model.geom('cube_geom').id])
    for a, b in zip(starts, ends):
        ax.plot(*np.array([a, b]).T, color='#a12b36', linewidth=1.)
    ax.scatter(*cube, color='#a12b36', s=20, marker='s', label='Block')
    points = np.vstack((data['actual_tcp_m'], data['tip_m'], cube))
    ax.set_box_aspect(np.maximum(np.ptp(points, axis=0), .1))
    ax.set(xlabel='World X (m)', ylabel='World Y (m)', zlabel='World Z (m)', title='Natural rope motion from the same hanging initial state')
    ax.legend(fontsize=8); save(fig, 'rope')

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 9))
    axes[0].plot(time, data['first_cast_distal_gap_m'], color='#28615e')
    axes[0].axhline(0., color='#a12b36', linestyle=':')
    axes[0].set_ylabel('Distal / block gap (m)')
    axes[0].set_title('First-cast surface gap, sampled rope speed and finite table-edge gap')
    axes[1].plot(time, np.linalg.norm(data['distal_velocities_m_s'], axis=2).max(axis=1), label='Fastest distal center', color='#b66b32')
    axes[1].plot(time, np.linalg.norm(data['tip_velocity_m_s'], axis=1), label='Tip', color='#28615e')
    axes[1].set_ylabel('Speed (m/s)'); axes[1].legend()
    axes[2].plot(time, data['edge_gap_m'], color='#28615e')
    axes[2].set_ylabel('Table-edge gap (m)')
    axes[2].set_xlabel('Simulation time (s)')
    for ax in axes: phase_lines(ax)
    save(fig, 'distances')
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    print(json.dumps(plot(parser.parse_args().directory), indent=2))

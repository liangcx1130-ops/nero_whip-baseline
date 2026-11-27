#!/usr/bin/env python3
"""Plot recorded versus optimized Nero references without rerunning dynamics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import mujoco
import numpy as np

from archive.legacy_whip.aim_whip import capsule_box_distance
from demonstrations import reference_slopes, sample_reference
from replay_task import load_recording


def tcp_path(model, joints, positions):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    qids = model.jnt_qposadr[joints]
    path = []
    for pose in positions:
        data.qpos[qids] = pose
        mujoco.mj_kinematics(model, data)
        path.append(data.site('right_grasp').xpos.copy())
    return np.asarray(path)


def convex_outline(points):
    points = sorted(set(map(tuple, np.asarray(points))))
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower, upper = [], []
    for chain, sequence in ((lower, points), (upper, reversed(points))):
        for point in sequence:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], point) <= 0:
                chain.pop()
            chain.append(point)
    return np.asarray(lower[:-1]+upper[:-1])


def closest_saved_rope(model, poses, times, window):
    """Geometry from saved states only; native contact remains a separate fact."""
    data = mujoco.MjData(model)
    rope = [g for g in range(model.ngeom) if (model.geom(g).name or '').startswith('rope_geom_')]
    rope.sort(key=lambda g: int(model.geom(g).name.rsplit('_', 1)[1]))
    distal = np.asarray(rope[int(np.floor(len(rope)*.75)):], dtype=int)
    cube = model.geom('cube_geom').id
    best = None
    for pose, time in zip(poses, times):
        if not window[0] <= time <= window[1]:
            continue
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        gaps, points = capsule_box_distance(data.geom_xpos[distal],
            data.geom_xmat[distal].reshape(-1, 3, 3)[:, :, 2],
            model.geom_size[distal, 1], model.geom_size[distal, 0],
            data.geom_xpos[cube], data.geom_xmat[cube].reshape(3, 3), model.geom_size[cube])
        index = int(np.argmin(gaps))
        if best is None or gaps[index] < best['surface_gap_m']:
            best = dict(time_s=float(time), surface_gap_m=float(gaps[index]),
                segment=model.geom(int(distal[index])).name,
                axis_point_world_m=points[index].tolist(), cube_world_m=data.geom_xpos[cube].tolist())
    return best


def plot(directory, output=None):
    directory = Path(directory).resolve()
    output = Path(output).resolve() if output is not None else directory/'comparison.png'
    metrics_path = output.with_suffix('.metrics.json')
    if output.exists() or metrics_path.exists():
        raise FileExistsError('Choose a new output filename; existing comparisons are preserved')
    report = json.loads((directory/'run.json').read_text())
    result = json.loads((directory/'result.json').read_text())
    model, saved_poses, saved_times, _ = load_recording(directory/'run.json')
    provenance = report['parameter_snapshot']['demonstration_optimization']
    speed = float(provenance['motion_speed_factor'])
    with np.load(directory/'reference.npz', allow_pickle=False) as reference:
        source_times = reference['source_times_s'].copy()
        raw = reference['raw_q_rad'].copy()
        optimized_times = reference['times_s'].copy()*speed
        optimized = reference['positions_rad'].copy()
    slopes = reference_slopes(optimized, optimized_times)
    aligned = np.asarray([sample_reference(optimized, optimized_times, t, 'pchip', slopes) for t in source_times])
    error = aligned-raw
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    raw_tcp = tcp_path(model, joints, raw)
    optimized_tcp = tcp_path(model, joints, optimized)
    aligned_tcp = tcp_path(model, joints, aligned)
    closest = closest_saved_rope(model, saved_poses, saved_times, provenance['first_forward_window_s'])
    contact = result.get('first_forward_contact') or report['metrics'].get('first_forward_contact')
    measurements = result.get('measurements', report.get('search_measurements', {}))
    counts = measurements.get('native_step_contact_counts', {})
    native_hit = bool(result.get('raw_first_forward_hit', report.get('first_forward_hit_success', False)))
    clean_hit = bool(result.get('first_forward_hit', False))
    status = 'CLEAN FIRST-FORWARD HIT' if clean_hit else ('CONTACT OBSERVED / NOT CLEAN' if native_hit else 'NO CLEAN FIRST-FORWARD HIT')
    metrics = dict(source_time_alignment='Optimized simulation time multiplied by motion speed factor',
        motion_speed_factor=speed, joint_rms_change_rad=float(np.sqrt(np.mean(error**2))),
        joint_rms_change_deg=float(np.rad2deg(np.sqrt(np.mean(error**2)))),
        maximum_joint_change_deg=float(np.rad2deg(np.max(abs(error)))),
        per_joint_maximum_change_deg=np.rad2deg(np.max(abs(error), axis=0)).tolist(),
        tcp_rms_change_m=float(np.sqrt(np.mean(np.sum((aligned_tcp-raw_tcp)**2, axis=1)))),
        tcp_maximum_change_m=float(np.linalg.norm(aligned_tcp-raw_tcp, axis=1).max()),
        closest_saved_distal_rope=closest, native_first_forward_contact=contact,
        native_first_forward_hit=native_hit, clean_first_forward_hit=clean_hit,
        completed=bool(report['completed']), numerically_valid=bool(report['numerically_valid']),
        contact_counts=counts, raw_j4_limit_violation_retained_in_reference_plot=True,
        interpretation='Reference similarity and sampled geometry only; native contacts determine hit, not projections')

    figure = plt.figure(figsize=(15, 10), layout='constrained')
    grid = figure.add_gridspec(7, 2, width_ratios=(1.15, 1.))
    colors = plt.get_cmap('tab10').colors
    phase_intervals = [(0., 6., '#e8eef7'), (6., 7., '#fff0d7'), (7., 8.6, '#e3f2e3')]
    for index in range(7):
        ax = figure.add_subplot(grid[index, 0])
        for start, end, color in phase_intervals:
            ax.axvspan(start, end, color=color, zorder=0)
        ax.plot(source_times, np.rad2deg(raw[:, index]), color='.35', lw=1.3, label='Recorded CSV')
        ax.plot(optimized_times, np.rad2deg(optimized[:, index]), color=colors[index], lw=1.3, label='Optimized reference')
        limits = np.rad2deg(model.jnt_range[joints[index]])
        if index == 3:
            ax.axhline(limits[0], color='crimson', ls=':', lw=1., label='Original J4 lower limit')
        ax.set_ylabel(f'J{index+1} (deg)')
        ax.set_xlim(0., source_times[-1])
        ax.grid(alpha=.18)
        if index == 0:
            ax.legend(fontsize=8, loc='upper left', ncol=2)
            ax.set_title('Same source-time phase: lift / backswing / forward', fontsize=11)
        if index < 6:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(f'Original recording time (s); robot runs at {speed:g}x')

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    mujoco.mj_kinematics(model, data)
    cube = model.geom('cube_geom').id
    offsets = np.array(np.meshgrid(*[[-1., 1.]]*3)).T.reshape(-1, 3)*model.geom_size[cube]
    corners = data.geom_xpos[cube]+offsets@data.geom_xmat[cube].reshape(3, 3).T
    for rows, axes, title in ((slice(0, 3), (0, 1), 'Top view: TCP path and target'),
                              (slice(3, 6), (0, 2), 'Side view: TCP path and target')):
        ax = figure.add_subplot(grid[rows, 1])
        ax.plot(raw_tcp[:, axes[0]], raw_tcp[:, axes[1]], color='.45', lw=1.4, label='Recorded TCP (FK)')
        ax.plot(optimized_tcp[:, axes[0]], optimized_tcp[:, axes[1]], color='#bd4132', lw=1.6, label='Optimized TCP (FK)')
        ax.add_patch(Polygon(convex_outline(corners[:, axes]), closed=True,
                             facecolor='#b8864b', edgecolor='#62451f', alpha=.75, label='Target cube'))
        if closest is not None:
            point = np.asarray(closest['axis_point_world_m'])
            ax.scatter(point[axes[0]], point[axes[1]], marker='D', s=45, color='#df9e17',
                       edgecolor='black', lw=.6, label='Closest saved distal axis point', zorder=5)
        if contact is not None:
            point = np.asarray(contact['position_world_m'])
            ax.scatter(point[axes[0]], point[axes[1]], marker='*', s=140, color='#0876a8',
                       edgecolor='white', lw=.6, label='Native first-forward contact', zorder=6)
        ax.set(xlabel='World X (m)', ylabel=f'World {"XYZ"[axes[1]]} (m)', title=title)
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(alpha=.2)
        if axes[1] == 1:
            ax.legend(fontsize=7, loc='best')

    notes = figure.add_subplot(grid[6, 1])
    notes.axis('off')
    warnings = ', '.join(f'{name}: {count}' for name, count in sorted(counts.items()) if count) or 'No recorded warning categories'
    notes.text(0., 1., f'Joint RMS difference: {metrics["joint_rms_change_deg"]:.2f} deg; max: {metrics["maximum_joint_change_deg"]:.2f} deg\n'
        f'TCP RMS difference: {metrics["tcp_rms_change_m"]*100:.1f} cm; max: {metrics["tcp_maximum_change_m"]*100:.1f} cm\n'
        + (f'Closest saved distal gap: {closest["surface_gap_m"]*1000:.2f} mm (20 ms saved states)\n' if closest else '')
        + 'Warnings: '+warnings+'\nCurves show TCP; markers show rope. Projection overlap does not prove a hit.',
        ha='left', va='top', fontsize=8, wrap=True)
    figure.suptitle(f'{directory.name}: {status}', fontsize=14, fontweight='bold',
                   color='#26743e' if clean_hit else '#9b4029')
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    return output, metrics_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    paths = plot(args.directory, args.output)
    print('\n'.join(map(str, paths)))

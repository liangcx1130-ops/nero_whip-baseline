"""Summarize completed comparisons and check the recorded final stack geometry."""
import argparse
import csv
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from compare import OUTPUT, PROJECT, WOOD

sys.path.insert(0, str(PROJECT))
from replay_task import load_recording


def summarize(report_path):
    model, positions, times, report = load_recording(report_path)
    assert report['numerically_valid'] and report['completed'], report['outcome']
    data = mujoco.MjData(model)
    wood = [model.geom(name).id for name in WOOD]
    keep = [0, 1, 3, 4]
    stack = report['stack_hit_audit']
    impact = report['short_impact_audit']['windows_s']['0.2']
    hit_times = {int(layer): row['first_contact']['time_s']
                 for layer, row in stack['blocks'].items() if row['first_contact']}
    first_layer = min(hit_times, key=hit_times.get) if hit_times else None
    wood_size = model.geom_size[wood, :3]
    ejection_audit = report['ejection_audit']
    exit_event = ejection_audit['first_separation']
    confirmed = ejection_audit['confirmed_time_s']
    before_exit = None
    if exit_event and confirmed is not None:
        index = np.searchsorted(times, exit_event['time_s'], side='left') - 1
        if index >= 0:
            data.qpos[:] = positions[index]
            mujoco.mj_kinematics(model, data)
            fourth = wood[3]
            tilt = np.rad2deg(np.arccos(np.clip(data.geom_xmat[fourth, 8], -1, 1)))
            before_exit = dict(time_after_hit_ms=1000 * float(times[index] - hit_times[3]),
                               layer_4_tilt_deg=float(tilt))
    gaps = []
    for qpos in positions:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        centers = data.geom_xpos[wood]
        rotations = data.geom_xmat[wood].reshape(-1, 3, 3)
        half_y = np.einsum('ij,ij->i', abs(rotations[:, 1, :]), wood_size)
        gaps.append(centers[2, 1] - half_y[2] - max(centers[keep, 1] + half_y[keep]))

    final_centers = np.asarray([block['center_m'] for block in stack['final_blocks']])
    origin = np.asarray([block['initial_center_m'] for block in
                         report['parameter_snapshot']['stacked_whip']['blocks']])
    expected_z = origin[keep, 2].copy()
    expected_z[2:] -= 2 * wood_size[2, 2]
    final_height_error = abs(final_centers[keep, 2] - expected_z)
    final_max_tilt = max(stack['final_blocks'][i]['tilt_deg'] for i in keep)
    final_window = np.asarray(gaps)[times > times[-1] - .2]
    return dict(
        case=report_path.parent.name,
        effective_friction=report['effective_contact_friction'],
        first_hit_layer=first_layer,
        hit_times_s=hit_times,
        target_hit=report['stacked_target_hit_success'],
        legacy_ejection=report['stacked_target_ejected_success'],
        ejection_event=exit_event if confirmed is not None else None,
        pre_ejection_sample=before_exit,
        peak_target_horizontal_displacement_first_200ms_mm=1000 * impact['maximum_horizontal_displacement'],
        target_momentum_change_first_200ms_ns=impact.get('momentum_change_ns'),
        max_sampled_positive_y_gap_mm=1000 * max(gaps),
        min_sampled_positive_y_gap_final_200ms_mm=1000 * min(final_window),
        remaining_final_max_drift_mm=1000 * np.linalg.norm(
            final_centers[keep, :2] - origin[keep, :2], axis=1).max(),
        remaining_final_max_height_error_mm=1000 * final_height_error.max(),
        remaining_final_max_tilt_deg=final_max_tilt,
        final_geometry_supports_restack=bool(final_height_error.max() <= .002 and final_max_tilt <= 5),
        frame_interval_s=float(np.median(np.diff(times))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    folder = parser.parse_args().output_dir
    results = [summarize(path) for path in sorted(folder.glob('mu*/run.json'))]
    if len(results) < 2:
        raise ValueError('Both full comparison runs are required')
    (folder / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    with (folder / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        print(json.dumps(result))


if __name__ == '__main__':
    main()

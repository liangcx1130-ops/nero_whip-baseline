"""Apply a finite half-sine +Y force to layer three from the settled state."""
import argparse
import csv
import hashlib
from itertools import product
import json

import mujoco
import numpy as np

from sweep import DURATION, HERE, SAMPLE, SETTLE, Experiment

OUTPUT = HERE / 'pulse'
BASE_DURATIONS = (10, 25, 50)
BASE_IMPULSES = (.05, .10, .15, .20, .25)


def half_sine_force(impulse_ns, duration_s, timestep_s, front_load=1.):
    """Use the mean force per native step, including any partial final step."""
    steps = int(np.ceil(round(duration_s / timestep_s, 12)))
    edges = np.minimum(np.arange(steps + 1) * timestep_s, duration_s)
    angle = np.pi * edges / duration_s
    if front_load != 1.:
        angle = np.pi * (1 - (1 - edges / duration_s)**front_load)
    cumulative = (impulse_ns / 2) * (1 - np.cos(angle))
    force = np.diff(cumulative) / timestep_s
    np.testing.assert_allclose(force.sum() * timestep_s, impulse_ns, rtol=1e-12, atol=1e-12)
    return force


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timestep-us', type=int, choices=(200, 100, 50), required=True)
    parser.add_argument('--tag', choices=('coarse', 'fine', 'check'), default='coarse')
    parser.add_argument('--durations-ms', type=float, nargs='+', default=BASE_DURATIONS)
    parser.add_argument('--impulses-ns', type=float, nargs='+', default=BASE_IMPULSES)
    parser.add_argument('--case', type=float, nargs=2, action='append', metavar=('MS', 'NS'),
                        help='Run a specific case. May be repeated.')
    args = parser.parse_args()
    cases = args.case or product(args.durations_ms, args.impulses_ns)
    cases = sorted(set(map(tuple, cases)))
    if any(not np.isfinite([ms, ns]).all() or ms <= 0 or ns < 0 for ms, ns in cases):
        parser.error('durations must be positive and impulses must be nonnegative')

    scene = HERE / 'scene.xml'
    dt = args.timestep_us / 1_000_000
    experiment = Experiment(scene, dt)
    results, frames = [], {}
    for duration_ms, impulse in cases:
        duration = duration_ms * 1e-3
        force = half_sine_force(impulse, duration, dt)
        outcome, trace = experiment.run(0., trace=args.tag == 'check', pulse_forces=force)
        outcome.pop('speed_m_s')
        result = dict(duration_ms=duration_ms, impulse_ns=impulse,
                      peak_applied_force_n=float(force.max()), **outcome)
        results.append(result)
        if trace:
            frames[f'{duration_ms:g}ms_{impulse:g}Ns'] = trace
        print(f'{duration_ms:4g} ms {impulse:.3f} N·s  '
              f'clear={outcome["separated_at_end"]} restack={outcome["success"]} '
              f'align={outcome["aligned_5mm"]} drift={outcome["final_max_drift_mm"]:.2f} mm', flush=True)

    OUTPUT.mkdir(exist_ok=True)
    stem = OUTPUT / f'{args.tag}_{args.timestep_us}us'
    metadata = dict(scene=str(scene), scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
                    mujoco_version=mujoco.__version__, timestep_s=dt, settle_s=SETTLE,
                    observe_s=DURATION, sample_s=SAMPLE, pulse_profile='half_sine_native_step_mean',
                    direction_world=[0, 1, 0], force_at='layer_3_com_equivalent_to_center_of_side_face',
                    start_from_rest=True, initial_max_drift_mm=experiment.initial_drift_m * 1000)
    stem.with_suffix('.json').write_text(json.dumps(dict(metadata=metadata, results=results), indent=2) + '\n')
    with stem.with_suffix('.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    if frames:
        stem.with_name(stem.name + '_traces.json').write_text(json.dumps(frames, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()

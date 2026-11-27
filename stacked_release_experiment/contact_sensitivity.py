"""Change one factor at a time in the layered wood contact diagnosis."""
import argparse
import json

import numpy as np

from contact_audit import OUTPUT, trace_contacts, write_csv
from pulse_sweep import half_sine_force
from sweep import HERE, Experiment

DURATION, IMPULSE = .010, .25
CASES = [('baseline', .5, 1.)] + [
    ('wood_friction', friction, 1.) for friction in (.025, .05, .075, .1, .2, .3, .4, .6)
] + [
    ('waveform', .5, shape) for shape in (2., 4., 8., 16., 32., 64.)
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timestep_us', type=int, choices=(50, 100))
    parser.add_argument('--window', action='store_true', help='Vary impulse at the low-friction success point.')
    args = parser.parse_args()
    dt = args.timestep_us / 1_000_000
    ex = Experiment(HERE / 'scene.xml', dt)
    rows = []
    cases = [('low_friction_window', .05, 1., j)
             for j in (.05, .075, .10, .15, .20, .225, .25, .275, .30)] if args.window else [
        (condition, friction, shape, IMPULSE) for condition, friction, shape in CASES
    ]
    for condition, friction, shape, impulse in cases:
        ex.model.geom_friction[ex.geoms, 0] = friction
        force = half_sine_force(impulse, DURATION, dt, front_load=shape)
        outcome, _ = ex.run(0., pulse_forces=force)
        states, _ = trace_contacts(ex, 0., force)
        first_clear = outcome['first_clear_s']
        split = states[round(first_clear / dt)-1] if first_clear and first_clear <= states[-1]['time_s'] else None
        row = dict(family=condition, wood_sliding_friction=friction, front_load_exponent=shape,
                   applied_impulse_ns=impulse, pulse_duration_s=DURATION,
                   peak_applied_force_n=float(force.max()),
                   fourth_omega_x_at_clear_rad_s=split['block4_omega_x'] if split else None,
                   fourth_abs_omega_at_clear_rad_s=float(np.linalg.norm(
                       [split[f'block4_omega_{axis}'] for axis in 'xyz'])) if split else None,
                   fourth_tilt_at_clear_deg=split['tilt4_deg'] if split else None,
                   fourth_tilt_at_100ms_deg=states[round(.1 / dt)-1]['tilt4_deg'], **outcome)
        rows.append(row)
        print(f'{condition:<14} friction={friction:g} waveform={shape:g} impulse={impulse:g}'
              f' clear={row["separated_at_end"]} restack={row["success"]}'
              f' aligned={row["aligned_5mm"]} tilt@100ms={row["fourth_tilt_at_100ms_deg"]:.3f}°'
              f' final drift={row["final_max_drift_mm"]:.2f} mm', flush=True)
    OUTPUT.mkdir(exist_ok=True)
    tag = 'low_friction_window' if args.window else 'sensitivity'
    stem = OUTPUT / f'{tag}_{args.timestep_us}us'
    write_csv(stem.with_suffix('.csv'), rows)
    stem.with_suffix('.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()

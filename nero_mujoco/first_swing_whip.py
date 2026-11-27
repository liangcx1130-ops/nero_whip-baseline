#!/usr/bin/env python3
"""Optimize native contact during the first outgoing swing."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

import cem_demonstration as cem
import continue_whip as continuation
from optimize_nero_demonstration import write_json


VERSION = 'first-outgoing-any-segment-v2'
NAMES = ('preparation_lift_m', 'forward_j1_deg', 'forward_j2_deg',
         'forward_start_source_s', 'joint2_advance_source_s',
         'early_j2_deg', 'early_j3_deg')
BOUNDS = np.array([[.10, .18], [0., 15.], [-8., 8.], [6.2, 7.2],
                   [-.16, .25], [-16., 16.], [-12., 12.]])
STD = np.array([.008, 2., 2., .12, .07, 3., 3.])
EXTENDED_BOUNDS = BOUNDS.copy()
EXTENDED_BOUNDS[4, 1] = .5
PROFILE = cem.ROOT/'build/continue_whip/screen_01/screen_04/result.json'


def summarize_phase(metrics, window, return_time, environment, minimum_impulse):
    end = window[1] if return_time is None else min(return_time, window[1])
    episodes = [event for event in metrics.get('contact_events', [])
                if event['eligible_first_forward']
                and window[0] <= event['time_s'] < end]
    impulse = sum(event['normal_impulse_ns'] for event in episodes)
    qualifying = [event for event in episodes if event['normal_impulse_ns'] >= minimum_impulse]
    contact = min(qualifying, key=lambda event: event['time_s']) if qualifying else None
    cutoff = end if contact is None else contact['time_s']
    interference = {}
    entire_swing = {}
    for time, category, value in environment:
        if time < end:
            entire_swing[category] = entire_swing.get(category, 0.) + value
        if time <= cutoff and time < end:
            interference[category] = interference.get(category, 0.) + value
    pre_action = metrics.get('pre_action_rope_cube_impulse_ns', 0.)
    if pre_action >= minimum_impulse:
        interference['pre_action_cube_contact'] = pre_action
        entire_swing['pre_action_cube_contact'] = pre_action
    return dict(window_s=list(window), first_return_s=return_time,
                assessment_end_s=end, contact=contact, forward_impulse_ns=impulse,
                contact_success=contact is not None,
                interference_before_contact_ns=interference,
                interference_during_first_swing_ns=entire_swing)


class FirstSwingRecorder(cem.CEMRecorder):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.front_maximum = -np.inf
        self.first_return = None
        self.phase_gap = None
        self.phase_closest = None
        self.launch_state = None
        self.environment = []

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        time = float(data.time) - self.model.opt.timestep
        monitor = self.progress
        if self.window[0] <= time <= self.window[1] and self.first_return is None:
            front = float(np.max(data.geom_xpos[monitor.geoms] @ monitor.direction))
            approach = float(data.geom_xpos[self.cube] @ monitor.direction)
            approach -= float(self.model.geom_size[self.cube] @ abs(monitor.direction)) + .2
            if front >= approach:
                self.front_maximum = max(self.front_maximum, front)
            if front < self.front_maximum - .005:
                self.first_return = time
        end = self.window[1] if self.first_return is None else self.first_return
        if time >= end:
            return
        if step % self.sample_every == 0 and time >= self.window[0] and self.launch_state is None:
            ids = np.array(monitor.geoms[monitor.first_distal:])
            vertical_axes = data.geom_xmat[ids].reshape(-1, 3, 3)[:, 2, 2]
            bottom = (data.geom_xpos[ids, 2]-abs(vertical_axes)*self.model.geom_size[ids, 1]
                      -self.model.geom_size[ids, 0])
            tip = self.model.site('rope_end').id
            mujoco.mj_jacSite(self.model, data, self.jacobian, None, tip)
            self.launch_state = dict(time_s=time,
                distal_minimum_surface_height_m=float(np.min(bottom)),
                tip_position_m=data.site_xpos[tip].tolist(),
                tip_velocity_m_s=(self.jacobian@pre_qvel).tolist())
        for index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if not ((a in self.rope) ^ (b in self.rope)):
                continue
            other = b if a in self.rope else a
            if other == self.cube:
                continue
            body = self.model.body(int(self.model.geom_bodyid[other])).name or ''
            if body.startswith(('left_', 'right_')):
                category = 'rope_robot'
            elif other == self.table:
                edge_distance = abs(abs(contact.pos[:2] - data.geom_xpos[self.table, :2])
                                    - self.model.geom_size[self.table, :2])
                if min(edge_distance) < .012:
                    category = 'rope_table_edge'
                elif time >= self.window[0]:
                    category = 'rope_table'
                else:
                    continue
            else:
                category = 'rope_other_environment'
            mujoco.mj_contactForce(self.model, data, index, self.force)
            if self.force[0] >= .001:
                self.environment.append((time, category, float(self.force[0])*self.model.opt.timestep))
        if not self.window[0] <= time < end or step % self.sample_every:
            return
        eligible = []
        for i, geom in enumerate(monitor.geoms):
            if monitor.return_latched[i]:
                continue
            mujoco.mj_jac(self.model, data, self.jacobian, None,
                          data.geom_xpos[geom], self.model.geom_bodyid[geom])
            if (self.jacobian @ pre_qvel) @ monitor.direction > .01:
                eligible.append(geom)
        if eligible:
            ids = np.array(eligible)
            gaps, points = cem.capsule_box_distance(data.geom_xpos[ids],
                data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2],
                self.model.geom_size[ids, 1], self.model.geom_size[ids, 0],
                data.geom_xpos[self.cube], data.geom_xmat[self.cube].reshape(3, 3),
                self.model.geom_size[self.cube])
            gap = float(np.min(gaps))
            if self.phase_gap is None or gap < self.phase_gap:
                index = int(np.argmin(gaps))
                geom = ids[index]
                mujoco.mj_jac(self.model, data, self.jacobian, None, points[index],
                              self.model.geom_bodyid[geom])
                self.phase_gap = gap
                self.phase_closest = dict(time_s=time, geom=self.model.geom(geom).name,
                    capsule_axis_point_m=points[index].tolist(),
                    cube_center_m=data.geom_xpos[self.cube].tolist(),
                    pre_solve_velocity_m_s=(self.jacobian@pre_qvel).tolist())

    def finish(self, data, report):
        super().finish(data, report)
        minimum = report['parameter_snapshot']['scene']['whip']['minimum_impulse_ns']
        phase = summarize_phase(report['metrics'], self.window, self.first_return,
                                self.environment, minimum)
        phase['minimum_outgoing_gap_m'] = self.phase_gap
        phase['closest_outgoing_sample'] = self.phase_closest
        phase['launch_state'] = self.launch_state
        phase['definition'] = 'Native outgoing contact onset before front retreats 5 mm in target approach corridor'
        report['first_swing'] = phase


def parameters(values, expanded=False):
    values = np.asarray(values, dtype=float)
    bounds = EXTENDED_BOUNDS if expanded else BOUNDS
    if (values.shape != (7,) or not np.all(np.isfinite(values))
            or np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1])):
        raise ValueError('Need seven bounded first-swing parameters')
    profile = json.loads(PROFILE.read_text())['continuation_parameters']
    profile[0], profile[1], profile[2], profile[4] = values[:4]
    base, forward, _ = continuation.parameters(profile)
    base[7] = 0. if expanded else float(values[4])
    early = dict(joint_offsets_deg=[0., float(values[5]), float(values[6]), 0., 0., 0., 0.],
                 start_s=4.5, rise_s=1.2, hold_s=1.4, fall_s=1.2)
    cem.validate_backswing_correction(early)
    return base, forward, early


def rank(result):
    if not result['valid'] or not result.get('hard_constraints_passed', False):
        return (2, 1, 1, 3., 100.)
    interference = result['first_swing_interference_ns']
    return (0, -int(result['first_swing_contact']), int(bool(interference)),
            result['first_swing_gap_m'], sum(interference.values()))


def evaluate(job, expanded=False):
    values, directory, seed = job
    base, forward, early = parameters(values, expanded)
    preparation = (4.5, 1.5, 'x', forward, early)
    if expanded:
        preparation += (.4, float(values[4]))
    result = cem.evaluate((base, directory, 45., 40., 0., seed, *preparation),
                          observer_factory=FirstSwingRecorder)
    result['first_swing_parameters'] = list(map(float, values))
    return score_result(result)


def score_result(result):
    directory = Path(result['directory'])
    report_path = directory/'run.json'
    phase = json.loads(report_path.read_text()).get('first_swing', {}) if report_path.exists() else {}
    result['first_swing_contact'] = bool(phase.get('contact_success', False))
    result['first_swing_interference_ns'] = phase.get('interference_during_first_swing_ns', {})
    result['first_swing_pre_contact_interference_ns'] = phase.get('interference_before_contact_ns', {})
    gap = phase.get('minimum_outgoing_gap_m')
    result['first_swing_gap_m'] = 3. if gap is None else gap
    result['first_swing_return_s'] = phase.get('first_return_s')
    result['contact_goal_passed'] = bool(result['valid'] and result.get('hard_constraints_passed', False)
        and result['first_swing_contact'] and not result['first_swing_interference_ns'])
    result['first_swing_score_version'] = VERSION
    result['first_swing_rank'] = rank(result)
    write_json(Path(directory)/'result.json', result)
    return result


def screen(expanded=False):
    profile = json.loads(PROFILE.read_text())['continuation_parameters']
    origin = np.array([profile[0], profile[1], profile[2], profile[4], 0., 0., 0.])
    samples = [origin]
    if expanded:
        for advance in (.25, .35, .45, .5):
            sample = origin.copy()
            sample[4] = advance
            samples.append(sample)
        for advance in (.35, .45):
            sample = origin.copy()
            sample[0], sample[4] = .12, advance
            samples.append(sample)
        for index in (5, 6):
            for angle in (-8., 8.):
                sample = origin.copy()
                sample[index] = angle
                samples.append(sample)
        sample = origin.copy()
        sample[4:6] = [.35, 8.]
        samples.append(sample)
        return samples
    for advance in (-.08, .08, .16, .25):
        sample = origin.copy()
        sample[4] = advance
        samples.append(sample)
    for j2 in (-12., -6., 6., 12.):
        sample = origin.copy()
        sample[5] = j2
        samples.append(sample)
    for j3 in (-8., 8.):
        sample = origin.copy()
        sample[6] = j3
        samples.append(sample)
    sample = origin.copy()
    sample[4:6] = [.16, 6.]
    samples.append(sample)
    return samples


def run(output, workers=6, rounds=2, seed=20261111, expanded=False):
    if workers < 1 or rounds < 0:
        raise ValueError('Need workers>=1 and rounds>=0')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    protected = [cem.CSV, cem.SOURCE, cem.SOURCE.with_suffix('.json'),
                 cem.BASE/'reference.npz', PROFILE, PROFILE.parent/'reference.npz']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    for name in ('first_swing_whip.py', 'cem_demonstration.py', 'continue_whip.py',
                 'two_stage_whip.py', 'clearance_first_whip.py', 'rear_clearance.py',
                 'optimize_nero_demonstration.py', 'demonstration_rope_layout.py'):
        (output/name).write_bytes((cem.ROOT/name).read_bytes())
    bounds = EXTENDED_BOUNDS if expanded else BOUNDS
    write_json(output/'config.json', dict(names=NAMES, bounds=bounds.tolist(),
        score_version=VERSION, workers=workers, rounds=rounds, seed=seed,
        protected_sha256=hashes, contact_goal='First outgoing contact by any rope segment',
        return_contacts_contribute_to_score=False,
        tcp_corridor_m=.4 if expanded else .25, expanded_timing=expanded))
    results = []
    rng = np.random.default_rng(seed)

    def save(status):
        write_json(output/'summary.json', dict(status=status, results=results,
            best=min(results, key=rank) if results else None))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = screen(expanded)
        for generation in range(rounds+1):
            label = 'screen' if generation == 0 else f'g{generation-1:02d}'
            jobs = [(p, output/f'{label}_{i:02d}', seed) for i, p in enumerate(samples)]
            for future in as_completed([pool.submit(evaluate, job, expanded) for job in jobs]):
                result = future.result()
                results.append(result)
                results.sort(key=lambda r: r['directory'])
                save(label)
                print(json.dumps(dict(trial=Path(result['directory']).name,
                    valid=result['valid'], first_contact=result['first_swing_contact'],
                    clean_contact=result['contact_goal_passed'], gap=result['first_swing_gap_m'],
                    phase_interference=result['first_swing_interference_ns'])), flush=True)
            if any(r['contact_goal_passed'] for r in results):
                break
            valid = sorted([r for r in results if r['valid'] and r.get('hard_constraints_passed', False)], key=rank)
            if not valid:
                break
            elites = np.array([r['first_swing_parameters'] for r in valid[:3]])
            mean = elites.mean(axis=0)
            std = np.maximum(.05*np.ptp(bounds, axis=1),
                             np.sqrt(.4*STD**2+.6*elites.var(axis=0)))
            samples = np.clip(rng.normal(mean, std, (12, 7)), bounds[:, 0], bounds[:, 1])
            samples[0] = valid[0]['first_swing_parameters']
    checks = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()}
    if not all(checks.values()):
        raise RuntimeError('Protected input changed')
    save('complete')
    summary = json.loads((output/'summary.json').read_text())
    summary['source_preserved'] = checks
    write_json(output/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--expanded', action='store_true')
    args = parser.parse_args()
    run(args.output_dir, args.workers, args.rounds, expanded=args.expanded)

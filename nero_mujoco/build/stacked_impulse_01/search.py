"""Bounded short-impact search around the accepted five-block gesture."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from build.stacked_mass_01.search import EjectionAudit
from control import RobotController
from demonstration_rope_layout import apply_layout
from demonstrations import reference_slopes, sample_reference, validate_reference
from optimize_nero_demonstration import ease
from run_task import run_scene
from stacked_whip import build_stacked_scene, DEFAULT_SOURCE
from tasks.common import force_on_geom

OUT = Path(__file__).resolve().parent
DEFAULT = dict(lift_deg=6., wrist_deg=0., advance_s=0., azimuth_deg=60., bend_deg=40., mass_factor=1.25)
BOUNDS = dict(lift_deg=(3., 9.), wrist_deg=(0., 10.), advance_s=(-.05, .07),
              azimuth_deg=(50., 70.), bend_deg=(25., 55.), mass_factor=(1.15, 1.5))


def validate_parameters(parameters):
    if set(parameters) != set(DEFAULT):
        raise ValueError('All six experiment parameters are required')
    for key, value in parameters.items():
        low, high = BOUNDS[key]
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f'{key} outside bounded local search')


def adjust_reference(path, times, columns, advance_s, wrist_deg):
    adjusted = path.copy()
    if advance_s:
        weight = ease((times-4.85)/.25)*(1-ease((times-5.85)/.45))
        weight = np.where((times > 4.85) & (times < 6.30), weight, 0.)
        source_times = times + advance_s*weight
        if np.any(np.diff(source_times) <= 0):
            raise ValueError('Time warp must remain strictly increasing')
        slopes = reference_slopes(path, times)
        for i, source_time in enumerate(source_times):
            if weight[i]:
                adjusted[i, columns] = sample_reference(path, times, source_time, 'pchip', slopes)[columns]
    wrist = ease((times-5.35)/.35)*(1-ease((times-5.90)/.40))
    wrist = np.where((times > 5.35) & (times < 6.30), wrist, 0.)
    adjusted[:, columns[3]] += np.deg2rad(wrist_deg)*wrist
    return adjusted


def build_candidate(parameters, folder):
    validate_parameters(parameters)
    scene, manifest = build_stacked_scene(DEFAULT_SOURCE, folder/'candidate.json',
        target_index=3, lift_deg=parameters['lift_deg'], rope_mass_factor=parameters['mass_factor'])
    model = mujoco.MjModel.from_xml_path(str(scene))
    controller = RobotController(model)
    columns = [controller.joints.index(model.joint(f'right_joint{i}').id) for i in range(1, 8)]
    times = np.asarray(manifest['scene']['whip']['demonstration_times_s'])
    path = adjust_reference(np.asarray(manifest['waypoints']['demonstration']), times,
                           columns, parameters['advance_s'], parameters['wrist_deg'])
    validate_reference(path, times, model.jnt_range[controller.joints], 5., 'pchip')
    manifest['waypoints']['demonstration'] = path.tolist()
    manifest['waypoints']['demonstration_slopes'] = reference_slopes(path, times).tolist()
    if parameters['azimuth_deg'] != 60. or parameters['bend_deg'] != 40.:
        data = mujoco.MjData(model)
        key = model.key('initial').id
        mujoco.mj_resetDataKeyframe(model, data, key)
        layout = apply_layout(model, data, manifest, parameters['azimuth_deg'], parameters['bend_deg'])
        tree = ET.parse(scene)
        node = tree.getroot().find("keyframe/key[@name='initial']")
        node.set('qpos', ' '.join(format(v, '.17g') for v in data.qpos))
        tree.write(scene, encoding='unicode')
        manifest['initial_rope_layout'] = layout
    manifest['short_impact_parameters'] = parameters
    manifest['xml_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
    scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return scene


class ImpactAudit(EjectionAudit):
    """Observe all target contact forces without applying forces or state changes."""
    def __init__(self, *args):
        super().__init__(*args)
        self.mass = float(self.model.body_mass[self.target_body])
        self.impact_windows = {str(t): dict(rope_impulse=np.zeros(3), block_impulse=np.zeros(3),
            block_normal_impulse=np.zeros(3), block_friction_impulse=np.zeros(3),
            other_impulse=np.zeros(3), angular_impulse=np.zeros(3), peak_horizontal_speed=0.,
            maximum_horizontal_displacement=0., final_velocity=np.zeros(3), elapsed_s=0.) for t in (.05, .1, .2)}
        self.initial_velocity = None
        self.rows = []
        self.previous_sample = -np.inf
        self.fast_ejected = False
        self.first_early_separation = None
        self.early_separation_start = None
        self.native_force = np.zeros(6)
        self.early_other_rope_impulse = 0.

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        timestamp = float(data.time)-self.model.opt.timestep
        if timestamp < 5.25:
            return
        first = self.records[self.target]['first_contact']
        if first is None and timestamp > 6.3:
            return
        if first is not None and self.initial_velocity is None:
            self.initial_velocity = pre_qvel[self.target_dof:self.target_dof+3].copy()
        elapsed = None if first is None else timestamp-first['time_s']
        position = data.geom_xpos[self.target_geom]
        velocity = data.qvel[self.target_dof:self.target_dof+3]
        rope_force, block_force, other_force, torque = np.zeros((4, 3))
        block_normal_force = np.zeros(3)
        supports = set()
        lower_normal = upper_normal = 0.
        for index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if self.target_geom not in (a, b):
                if elapsed is not None and elapsed <= .2 and ((a in self.rope and b in self.lookup) or (b in self.rope and a in self.lookup)):
                    mujoco.mj_contactForce(self.model, data, index, self.native_force)
                    self.early_other_rope_impulse += max(0.,float(self.native_force[0]))*self.model.opt.timestep
                continue
            other = b if a == self.target_geom else a
            mujoco.mj_contactForce(self.model, data, index, self.native_force)
            force = force_on_geom(contact, self.native_force, self.target_geom)
            sign = 1. if b == self.target_geom else -1.
            torque += np.cross(contact.pos-data.xipos[self.target_body], force)
            torque += sign*contact.frame.reshape(3, 3).T@self.native_force[3:]
            if other in self.rope:
                rope_force += force
            elif other in self.other_blocks:
                block_force += force
                block_normal_force += sign*contact.frame.reshape(3, 3)[0]*self.native_force[0]
                layer = self.lookup[other]['layer']
                if contact.dist <= .0005:
                    supports.add(layer)
                if layer < self.target:
                    lower_normal += max(0., float(self.native_force[0]))
                else:
                    upper_normal += max(0., float(self.native_force[0]))
            else:
                other_force += force
        speed = float(np.linalg.norm(velocity[:2]))
        distance = float(np.linalg.norm(position[:2]-self.origin[:2]))
        if elapsed is not None:
            for span, record in self.impact_windows.items():
                if elapsed < float(span):
                    dt = self.model.opt.timestep
                    record['rope_impulse'] += rope_force*dt
                    record['block_impulse'] += block_force*dt
                    record['block_normal_impulse'] += block_normal_force*dt
                    record['block_friction_impulse'] += (block_force-block_normal_force)*dt
                    record['other_impulse'] += other_force*dt
                    record['angular_impulse'] += torque*dt
                    record['peak_horizontal_speed'] = max(record['peak_horizontal_speed'], speed)
                    record['maximum_horizontal_displacement'] = max(record['maximum_horizontal_displacement'], distance)
                    record['final_velocity'] = velocity.copy()
                    record['elapsed_s'] = elapsed+dt
            extent = abs(data.geom_xmat[self.target_geom].reshape(3,3))@self.model.geom_size[self.target_geom]
            clearance = float(np.max(abs(position[:2]-self.origin[:2])-extent[:2]-.025))
            separated = clearance > .005 and not supports
            if not separated:
                self.early_separation_start = None
            elif self.early_separation_start is None and elapsed <= .2 and position[2] >= self.origin[2]-.025 and speed >= .3:
                self.early_separation_start = timestamp
            elif self.early_separation_start is not None and timestamp-self.early_separation_start >= .05:
                self.fast_ejected = True
                if self.first_early_separation is None:
                    self.first_early_separation = self.early_separation_start
        if timestamp <= 6.5 and timestamp-self.previous_sample >= .001-1e-9:
            self.previous_sample = timestamp
            self.rows.append([timestamp, *position, *velocity, *data.qvel[self.target_dof+3:self.target_dof+6],
                *rope_force, *block_force, *other_force, *torque, lower_normal, upper_normal,
                float(2 in supports), float(4 in supports)])

    def finish(self, data, report):
        super().finish(data, report)
        windows = {}
        for span, record in self.impact_windows.items():
            result = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in record.items()}
            if self.initial_velocity is not None:
                measured = self.mass*(record['final_velocity']-self.initial_velocity)
                gravity = self.mass*self.model.opt.gravity*record['elapsed_s']
                predicted = record['rope_impulse']+record['block_impulse']+record['other_impulse']+gravity
                result['momentum_change_ns'] = measured.tolist()
                result['contact_plus_gravity_impulse_ns'] = predicted.tolist()
                result['momentum_balance_error_ns'] = (measured-predicted).tolist()
            windows[span] = result
        report['short_impact_audit'] = dict(windows_s=windows,
            target_fast_ejected=bool(self.fast_ejected and report['stacked_target_hit_success']),
            first_early_separation_s=self.first_early_separation,
            other_layer_rope_impulse_first_200ms_ns=self.early_other_rope_impulse,
            criterion='Target clears original column within 200 ms of first force contact, near original height, '
                      'with horizontal speed >=0.3 m/s and no block contact for 50 ms. Other blocks need not restack.')
        header = ['time_s','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s','wx_rad_s','wy_rad_s','wz_rad_s',
            'rope_fx_n','rope_fy_n','rope_fz_n','blocks_fx_n','blocks_fy_n','blocks_fz_n',
            'other_fx_n','other_fy_n','other_fz_n','tx_nm','ty_nm','tz_nm','lower_normal_n','upper_normal_n','touch_layer2','touch_layer4']
        with self.output.with_name('impact.csv').open('w',newline='') as stream:
            writer = csv.writer(stream); writer.writerow(header); writer.writerows(self.rows)


def score_report(report):
    audit = report['stack_hit_audit']
    contacts = [(v['first_contact']['time_s'],int(k)) for k,v in audit['blocks'].items() if v['first_contact']]
    first_layer = min(contacts)[1] if contacts else None
    feasible = bool(report['numerically_valid'] and report['completed'] and report['stacked_target_hit_success']
        and first_layer == 3 and not audit['direct_robot_block_impulses_ns']
        and audit['robot_table_normal_impulse_ns'] <= 1e-5 and audit['table_edge_contact']['normal_impulse_ns'] <= 1e-5
        and audit['rope_robot_normal_impulse_ns'] <= .0005)
    early = report['short_impact_audit']
    window = early['windows_s']['0.2']
    score = (window['maximum_horizontal_displacement']+.05*window['peak_horizontal_speed']
             -.1*early['other_layer_rope_impulse_first_200ms_ns']
             +.2*early['target_fast_ejected']) if feasible else -1.
    return dict(feasible=feasible, score=float(score), first_layer=first_layer,
        early_displacement_m=window['maximum_horizontal_displacement'],
        early_peak_speed_m_s=window['peak_horizontal_speed'], fast_ejected=early['target_fast_ejected'])


def run_candidate(job):
    name, parameters = job
    folder = OUT/name
    folder.mkdir(exist_ok=False)
    started = time.monotonic()
    try:
        scene = build_candidate(parameters, folder)
        report = run_scene(scene, folder/'run.json', duration=6.35, headless=True, record_frames=False,
                           seed=20261109, observer_factory=ImpactAudit)
        result = dict(name=name, parameters=parameters, **score_report(report),
                      ejected=report['stacked_target_ejected_success'], valid=report['numerically_valid'],
                      completed=report['completed'], hit=report['stacked_target_hit_success'])
    except (ValueError, RuntimeError) as error:
        result = dict(name=name, parameters=parameters, feasible=False, score=-2., rejected=str(error))
    result['elapsed_s'] = time.monotonic()-started
    folder.joinpath('result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


def run_batch(jobs):
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_candidate, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            OUT.joinpath('batch_progress.json').write_text(json.dumps(results,indent=2)+'\n')
    return results


def coarse():
    cases = dict(control={}, lift_low=dict(lift_deg=4.5), lift_high=dict(lift_deg=7.5),
        wrist_plus=dict(wrist_deg=6.), advance=dict(advance_s=.04),
        layout_left=dict(azimuth_deg=55.), layout_right=dict(azimuth_deg=65.),
        heavy_lower=dict(mass_factor=1.35,lift_deg=4.5), lighter=dict(mass_factor=1.15))
    rows = run_batch([(name,dict(DEFAULT,**changes)) for name,changes in cases.items()])
    OUT.joinpath('coarse.json').write_text(json.dumps(rows,indent=2)+'\n')


def cem():
    rows = json.loads(OUT.joinpath('coarse.json').read_text())
    feasible = [row for row in rows if row['feasible']]
    if not feasible:
        raise RuntimeError('No feasible coarse candidate for local CEM')
    best = max(feasible, key=lambda row: row['score'])
    keys = ['wrist_deg', 'lift_deg', 'advance_s']
    mean = np.array([best['parameters'][key] for key in keys])
    sigma = np.array([2., .6, .02])
    floor = np.array([.3, .1, .003])
    lower = np.array([BOUNDS[key][0] for key in keys])
    upper = np.array([BOUNDS[key][1] for key in keys])
    rng = np.random.default_rng(20261109)
    generations = []
    for generation in range(2):
        samples = np.clip(rng.normal(mean, sigma, (6, 3)), lower, upper)
        samples[0] = mean
        jobs = [(f'cem_{generation}_{i}', dict(best['parameters'], **dict(zip(keys, map(float, sample)))))
                for i, sample in enumerate(samples)]
        results = run_batch(jobs)
        rows.extend(results)
        elites = sorted([row for row in results if row['feasible']], key=lambda row: row['score'], reverse=True)[:2]
        if elites:
            points = np.array([[row['parameters'][key] for key in keys] for row in elites])
            mean = points.mean(axis=0)
            sigma = np.maximum(floor, .5*sigma+.5*points.std(axis=0))
        best = max((row for row in rows if row['feasible']), key=lambda row: row['score'])
        generations.append(dict(generation=generation, results=results, elite_names=[row['name'] for row in elites],
                                next_mean=mean.tolist(), next_std=sigma.tolist()))
        OUT.joinpath('cem_summary.json').write_text(json.dumps(dict(seed=20261109, dimensions=keys,
            population=6, elite_count=2, generations=generations, best=best, results=rows), indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['coarse','cem'])
    args=parser.parse_args()
    assert mujoco.__version__ == '4.0.0'
    if args.stage == 'coarse':
        coarse()
    else:
        cem()
